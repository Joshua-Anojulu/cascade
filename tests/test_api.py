"""Tests for the four endpoints, and for the contract the page depends on.

web/index.html reads named fields out of these answers and styles the page from
their values. Renaming a field or letting a new severity or status through would
leave the page blank or unstyled with nothing failing, so the names and the
allowed values are pinned here. The endpoint functions are called directly, so
no HTTP client is needed.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

# Everything else in this suite runs on the standard library. These tests need
# the web layer, so they are skipped rather than breaking the whole run for
# somebody who has not installed requirements.txt yet.
fastapi = pytest.importorskip("fastapi", reason="pip install -r requirements.txt")
HTTPException = fastapi.HTTPException

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api.main import ListText, Request, analyse, drugs, read, roles_for  # noqa: E402

PAGE = (ROOT / "web" / "index.html").read_text(encoding="utf-8")

DEMO = ["simvastatin", "diltiazem", "erythromycin", "grapefruit juice",
        "metoprolol", "omeprazole", "warfarin"]
MESSY = ("Zocor 40mg at bedtime\nCardizem CD 180 daily\n"
         "erythromycin 500 four times a day (new, for chest infection)\n"
         "grapefruit juice with breakfast\nToprol XL 50\nPrilosec 20\n"
         "Coumadin 5mg Mon/Wed/Fri\nlisinopril 10")

# The page styles a finding by its severity and a reading by its status, with one
# CSS rule per value. A value outside these sets would be drawn unstyled.
SEVERITIES = {"high", "moderate", "low", "none"}
STATUSES = {"matched", "not_covered", "ambiguous"}


def finding_fields(finding: dict) -> None:
    assert set(finding) == {
        "enzyme", "substrate", "substrate_class", "aucr", "severity", "severity_range",
        "fm", "inhibitors", "inducers", "capped", "assumptions",
    }
    assert set(finding["aucr"]) == {"low", "point", "high", "independent_high"}
    assert finding["severity"] in SEVERITIES
    assert set(finding["severity_range"]) <= SEVERITIES
    assert len(finding["fm"]) == 2
    assert finding["aucr"]["low"] <= finding["aucr"]["point"] <= finding["aucr"]["high"]
    for contributor in finding["inhibitors"] + finding["inducers"]:
        assert set(contributor) == {"drug", "role", "strength"}
    assert isinstance(finding["assumptions"], list)


# --- the endpoints ------------------------------------------------------------

def test_the_drug_list_is_the_fda_table():
    answer = drugs()
    assert answer["count"] == len(answer["drugs"]) == 205
    assert "simvastatin" in answer["drugs"]
    assert answer["drugs"] == sorted(answer["drugs"])


def test_the_demo_regimen_answers_with_the_two_views_and_the_cascade():
    answer = analyse(Request(drugs=DEMO))
    assert set(answer) == {"resolved", "unlisted", "findings", "pairwise", "cascades",
                           "strong_cap", "disclaimer"}
    assert answer["unlisted"] == []
    assert "not clinical decision support" in answer["disclaimer"]

    for finding in answer["findings"] + answer["pairwise"]:
        finding_fields(finding)

    assert len(answer["cascades"]) == 1
    row = answer["cascades"][0]
    assert set(row) == {"finding", "pairwise_severity", "pairwise_aucr", "severity_steps"}
    finding_fields(row["finding"])
    assert row["finding"]["substrate"] == "simvastatin"
    assert row["finding"]["severity"] == "high"
    assert row["pairwise_severity"] == "moderate"
    assert row["pairwise_aucr"] < row["finding"]["aucr"]["point"]
    assert row["severity_steps"] == 1


def test_a_brand_name_is_resolved_and_an_unlisted_one_is_reported():
    answer = analyse(Request(drugs=["Zocor", "ibuprofen"]))
    resolved = {row["input"]: row for row in answer["resolved"]}
    assert set(resolved["Zocor"]) >= {"input", "drug", "status"}
    assert resolved["Zocor"]["drug"] == "simvastatin"
    assert resolved["Zocor"]["status"] == "synonym"
    assert resolved["ibuprofen"]["drug"] is None
    assert answer["unlisted"] == ["ibuprofen"]


def test_too_long_a_list_is_refused():
    with pytest.raises(HTTPException) as raised:
        analyse(Request.model_construct(drugs=["simvastatin"] * 41))
    assert raised.value.status_code == 422


def test_the_messy_example_reads_to_the_demo_regimen():
    answer = read(ListText(text=MESSY))
    assert set(answer) >= {"items", "drugs", "not_covered", "ambiguous", "model", "note"}
    assert answer["drugs"] == DEMO
    assert answer["not_covered"] == ["lisinopril"]
    for item in answer["items"]:
        assert set(item) >= {"text", "start", "end", "status", "confidence",
                             "read_as", "kind", "drugs", "others"}
        assert item["status"] in STATUSES
        assert MESSY[item["start"]:item["end"]] == item["text"], "the page echoes these spans"
        if item["status"] == "ambiguous":
            assert item["choices"] and all(set(c) == {"read_as", "drugs", "others"}
                                           for c in item["choices"])


def test_a_question_carries_its_choices():
    answer = read(ListText(text="Epidiolex 100mg/ml"))
    asked = [item for item in answer["items"] if item["status"] == "ambiguous"]
    assert asked, "this one is the open question the README describes"
    assert len(asked[0]["choices"]) == 2


def test_one_drug_can_be_traced_back_to_the_fda_page():
    answer = roles_for("Zocor")
    assert answer["drug"] == "simvastatin"
    assert {"enzyme": "CYP3A", "role": "substrate", "strength": "sensitive"} in answer["roles"]
    assert answer["source_url"].startswith("https://www.fda.gov/")
    with pytest.raises(HTTPException) as raised:
        roles_for("ibuprofen")
    assert raised.value.status_code == 404


# --- the page's side of the contract -------------------------------------------

def test_the_page_knows_every_status_and_severity_the_api_can_send():
    statuses = re.search(r"const STATUS = \{(.+?)\}", PAGE, re.S)
    assert statuses, "the page labels each reading status"
    assert STATUSES <= set(re.findall(r"(\w+):", statuses.group(1)))
    for severity in SEVERITIES - {"none"}:
        assert f".badge.{severity}" in PAGE and f".finding.{severity}" in PAGE


def test_the_page_and_the_tests_use_the_same_messy_example():
    quoted = re.search(r"const MESSY = `(.*?)`", PAGE, re.S)
    assert quoted and quoted.group(1) == MESSY
