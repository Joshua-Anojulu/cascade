# Cascade

Cascade takes a list of medicines, typed the way people really type it, and looks at the whole list at once instead of two medicines at a time. Several medicines can each slow the same part of the liver a little, and that pile-up belongs to the group rather than to any pair, so a checker that compares pairs can report less than the whole list adds up to. I built it for a hackathon, to show why checking pairs is not enough.

**This is an educational prototype, not medical advice.** It describes published classes of drugs, never a patient, and must not be used to make or change treatment.

![Two columns of the running page. Left, "One pair at a time": simvastatin via CYP3A, 2.9 times predicted exposure, range 1.7 to 5.0, banded moderate, one contributing drug, diltiazem. Right, "The whole list at once": the same drug, 5.9 times, range 2.7 to 13.0, banded high, three contributing drugs, diltiazem, erythromycin and grapefruit juice. Above both, a red banner: one pair at a time, the worst reads moderate; all together, these drugs read high.](docs/cascade.png)

That is a real run on the example list in this repo. Seven medicines go in, three of them moderate inhibitors of the same enzyme. No pair of them predicts more than 2.9 times the usual exposure of simvastatin, which sits in the band the FDA uses for a moderate inhibitor. The three together predict 5.9 times, the band the FDA uses for a strong one. Take any one of the three away and it falls back to 4.5 times, moderate again.

That is not one lucky example. Of every combination of three inhibitors and one substrate in the FDA table, 78,753 of 1,341,070 (5.9%) land in a higher band as a group than any pair of the same drugs does, and 8,981 of those move from moderate to high. `python evaluate.py` counts them in a few seconds.

Every number comes from one public source: the FDA's table of drugs that interact with CYP enzymes, and the class definitions printed with it (205 drugs, 285 published roles, retrieved 31 October 2026, [link below](#credits)). Nothing in the model is fitted or hand-tuned. The one trained part is the piece that reads the list, and it never touches a number in a finding. Nothing calls an outside service and nothing needs an API key.

### Try it

```bash
pip install -r requirements.txt
uvicorn api.main:app --port 8000      # then open http://127.0.0.1:8000
```

There is no website to visit. It runs on your own machine, and the list you paste stays there.

## What a pairwise check misses, counted

A patient on seven drugs makes 21 pairs, and the combined effect of three inhibitors of one enzyme appears in none of them. Taking the FDA's index table of 205 drugs and enumerating every combination in it:

| Combination | Count | Understated by a pairwise view |
| --- | --- | --- |
| 2 inhibitors of one enzyme + 1 substrate | 84,302 | 8,057 (9.6%) |
| 3 inhibitors of one enzyme + 1 substrate | 1,341,070 | 78,753 (5.9%) |

"Understated" means the full model's severity band is higher than the band any single pair of those same drugs reaches. Of the three-inhibitor cases, 8,981 move from moderate to high: the combination lands in the exposure band the FDA uses to define a strong inhibitor while no pair exceeds moderate. A further 69,772 move from low to moderate, and those are invisible to any checker that does not surface weak-inhibitor pairs.

Drawing random 7-drug lists from the same table, 3.1% contain at least one understated finding (62 of 2,000, seed 20261108).

`python evaluate.py` reproduces all of it. The combination counts are exhaustive, not sampled; the random-list figure uses the fixed seed above. `tests/test_model.py` pins the counts and the worked example, so a change to the model that moves them fails the tests, and counts the same space a second way as a cross-check: weighting class combinations has to give the same total as walking drug names.

## Reading the list people actually have

Few people type "simvastatin" alone on a line. They paste a pharmacy printout or write "Zocor 40 at night, simvistatin, the Biaxin from urgent care". Cascade's original resolver looked up exact names and 84 brand aliases. On 80 realistic lists it found 15% of the table drugs when it looked up each line or comma-separated piece whole, and 50% when it looked up every window of one to four words, the same windows the reader uses.

So Cascade has a reader, `core/reader.py`. It runs on the same server as the rest; the text goes nowhere else.

![The running page reading the example list. The pasted text, "Zocor 40mg at bedtime, Cardizem CD 180 daily, erythromycin 500 four times a day (new, for chest infection), grapefruit juice with breakfast, Toprol XL 50, Prilosec 20, Coumadin 5mg Mon/Wed/Fri, lisinopril 10", is echoed with each medicine highlighted, and below it a row per reading: Zocor to simvastatin, Cardizem to diltiazem, erythromycin, grapefruit juice, Toprol to metoprolol, Prilosec to omeprazole, Coumadin to warfarin, and lisinopril marked "not in the FDA table".](docs/reading.png)

1. **Windows.** The text is split at lines, commas and "and", then into windows of one to four words. Doses, forms and release codes ("40MG", "TAB", "XL") are stripped.
2. **Candidates.** Each window retrieves its eight closest names from a dictionary of 1,967 by character n-gram TF-IDF cosine, so "simvistatin" still lands near "simvastatin". The dictionary holds the 205 FDA table drugs and 387 brand names that mean one of them: 302 from RxNorm (via the RxNav API, 2 November 2026), 82 from Cascade's existing alias file and 3 added by hand. It also holds the 300 most prescribed US drugs (ClinCalc, 2024) with their brands and ingredients, so a common medicine outside the table is recognised as outside it rather than mistaken for one inside it.
3. **The network.** One hidden layer of 32 units scores every window-candidate pair: is this the drug the person meant? It sees 16 features: string similarity of several kinds, how much the window looks like ordinary English (from a separate character model), and how much better this candidate fits than the best candidate that means a different drug. That margin against a rival is how it learns not to read Celexa as Celebrex just because the strings are close.
4. **Three rules around it**, each for a failure no string score can fix:
   - **Common English words are never fuzzy-matched.** The 47,882 commonest words (wordfreq's top 50,000, less any that is itself a drug name) are matched only if they are a drug name exactly. "pipeline" is one letter from piperine and "program" one from Prograf. A word list tells a real word from a typo; similarity cannot.
   - **Habit words match only exactly.** "smoker", "grapefruit" and "birth control pill" are English words themselves.
   - **A combination the FDA lists as one row** (lopinavir and ritonavir) absorbs its parts when they are written together.
5. **Outcomes.** A confident reading becomes a drug. A known medicine outside the table is named and marked not covered. Two plausible drugs become a question, though on the blind lists below that path almost never fired. Anything weaker stays unread and is left unhighlighted on the page, visible rather than silently dropped.

**Training** (`train_reader.py`) builds 29,757 rows: every dictionary name, exactly and misspelled the ways people misspell (dropped, doubled or swapped letters, neighbouring keys, wrong vowels, sound-alike spellings, words cut short); 15,440 English words and phrases, 2,440 of them chosen because they sit near a drug name; and 385 real medicine names hidden from the network's dictionary, so it learns that a drug-like name near a known one is not that one.

Thresholds are set on a separate validation set. They maximise correct readings while keeping wrong readings under 0.5% of those accepted, unknown names read as a table drug under 1%, and English words read as a table drug under 0.2%. On that validation set, 86% of the names held out of the dictionary were left unread or asked about, 9.5% were read as some other medicine outside the table, and 0.9% as a table drug. Every random choice is seeded, and retraining reproduces `data/reader_model.json` byte for byte.

### How well it reads

| Test | Result |
| --- | --- |
| **Blind lists**: 80 lists with answer keys, written by a separate agent that never saw the reader; run once, after the model was frozen | **67 of 80 read exactly. Table drugs: precision 99.1%, recall 95.2%.** Precision is 96.5% if reading a mention the key marks as genuinely ambiguous counts as an error |
| The same lists, exact lookup only | Each line or piece looked up whole: 6 of 80, recall 15.2%. Every window of one to four words looked up: 27 of 80, recall 50.2%, precision 99.2% |
| Blind lists by style | narrative 12/12, clinician 12/13, patient 21/26, caregiver 16/21, pharmacy printout 6/8 |
| Look-alike pairs from ISMP's List of Confused Drug Names: 114 tests of a name typed exactly against its listed partner (85 distinct names), 342 misspelled | Never read as its listed partner. Typed exactly: 94 read correctly, 4 asked about, 16 left unread (names the dictionary does not hold). Misspelled: 5 read as a third medicine, none of them a table drug |
| New-seed misspellings: five of each of the 624 names that mean a table drug, with more two- and three-letter errors than training | 87.2% read correctly, 0.13% read as the wrong drug, 12.7% left unread. A new seed still repeats some strings: 477 of the 3,120 also occur in training. On the 2,557 that occur in neither training nor validation: 86.5% correct, 0.16% wrong, 13.3% unread |
| Validation, the training mix | 93.7% read correctly, 0.05% wrong. A linear model on the same features: 88.9% |

The ISMP test was used during development. An earlier build read names it did not know as their nearest neighbour (Serzone as Lorzone), and holding real names out of training came from that finding. So that test is not blind; the 80 lists are.

**What the blind lists caught** (model v1.0, frozen before the run):

- **Two wrong drugs, both look-alike traps.** QUININE was read as quinidine, because quinine is not in the dictionary. "Zantac 360" was read as ranitidine: Zantac 360 is famotidine, but Cascade's alias file and RxNorm's "Zantac" brand both name ranitidine.
- **Eleven missed drugs.** An abbreviation and a supplement brand it never learned (TMP-SMX, BioPerine); two first-letter misspellings (Zarelto, Symbalta), because the typo model assumes the first letter is right; three misspelled habit words, matched only exactly by design (grapefuit juice, birth controll pill, St Johns wart); "Singular" for Singulair, which is a real word; Multac for Multaq; an oral contraceptive written as its two ingredients; and "fenytoin", where it asked (phenytoin or mephenytoin?) instead of reading.
- **All 5 mentions the answer key marks as genuinely ambiguous got a reading instead of a question** ("buspropion": bupropion or buspirone?). It asked 3 questions in all: the fenytoin one, and two whose choices were both wrong (Epidiolex as Epitol or Lasolex; Combivir as Combivent or Combigan). The question path fires too rarely and not where it should.
- **Medicines outside the table:** 137 of the key's 198 were named as the key names them. Most of the rest were left unread, read as part of a combination product (sulfamethoxazole inside Bactrim), or named differently but correctly ("lithium" for lithium carbonate). 10 readings named a different medicine, among them valganciclovir as valacyclovir, Trintellix as Trilipix, and three pulled off course by a schedule or unit word in the same window. These change a "not in the table" note, never the analysis.

Reading those errors exposed two bugs in the rules, not the network. A window could end on a schedule word ("Zyvox 600 mg BID" became BiDil), and a one-letter token slipped past the English check ("fentanyl 50 mcg/h" became Centany). Both are fixed in rules v1.1, which is what runs now. Re-running the same lists gives the same table-drug results (67 of 80, 99.1% and 95.2%) and removes those three wrong readings outside the table, leaving 7. It also asks 1 question instead of 3, because two of the three came from windows ending on a schedule or filler word, so those names are now left unread. The one question left (Epidiolex) still offers two wrong choices. That second run is not blind. Both fixes are pinned in `tests/test_reader.py`: taking either rule out again brings BiDil, Twilite and Centany straight back.

## Where the numbers come from

The FDA defines its interaction classes by observed exposure changes, and every class is a range:

| Class | Definition |
| --- | --- |
| Strong inhibitor | AUC of a sensitive substrate x5 or more |
| Moderate inhibitor | x2 to x5 |
| Weak inhibitor | x1.25 to x2 |
| Strong / moderate / weak inducer | AUC down 80%+ / 50 to 80% / 20 to 50% |
| Sensitive substrate | AUC x5 or more with a strong inhibitor |
| Moderately sensitive substrate | x2 to x5 with a strong inhibitor |

Those ranges are carried through the arithmetic, so every prediction is an interval. For one enzyme with remaining fractional activity A and fraction metabolised fm:

```
AUCR = 1 / (fm * A + (1 - fm))
```

A single reversible inhibitor contributes `r = [I]/Ki`, and from the class definition `r` is exactly the fold change minus one. Several reversible inhibitors of the same enzyme add in `r`:

```
A = 1 / (1 + sum(r))
```

The fraction metabolised is derived rather than assumed. Inverting the substrate class definition over the range of inhibitors that qualify as strong gives fm between 0.84 and 1.0 for a sensitive substrate, and 0.53 to 1.0 for a moderately sensitive one. The FDA's strong class is open-ended ("5-fold or more"), so the model caps it at 20-fold to keep the arithmetic finite; both lower bounds come from that cap, and any result that reaches it is shown as 20+. There is no "default fm of 0.5" anywhere in this project; a substrate with no published class gets no number at all.

**How much that cap matters.** It is the one number in the model nobody published, so I counted the whole table again at other caps. From 15-fold upward nothing moves: the same 78,753 of 1,341,070 (5.9%) at 15, 20, 30 and 100. Below that it jumps about, because several class combinations sit on a band edge: 30.0% at a 10-fold cap, 35.8% at 12. So the share this README reports is the one the model gives at every cap I tried from 15 upward, and a tighter cap would make the claim larger, not smaller. `python evaluate.py --cap 10` recounts it.

**The model is calibrated against the definitions it is built from.** For a single inhibitor acting on a sensitive substrate, the geometric mean of the predicted interval lands inside that inhibitor's own FDA class every time: a weak inhibitor reads 1.25 to 2, a moderate 2 to 5, a strong 5 or more. That is a property of the arithmetic, not a fit, and `test_single_inhibitor_reads_back_in_its_own_class` checks all three classes. It is also why the severity bands reuse the FDA thresholds: "high" means the exposure change a single strong inhibitor is defined to cause.

### Two corrections worth stating out loud

**The combination rule.** Fractional inhibitions are often combined as `1 - prod(1 - theta)`. That treats each inhibitor as acting on a separate pool of enzyme and overstates the result. For three moderate inhibitors it predicts up to 125x where competitive combination predicts 13x. Cascade uses the competitive form and reports the independent figure beside it as an upper bound, so the assumption is visible instead of buried.

**What the baseline actually is.** The pairwise comparison is not a third-party checker. It is this same model run over one pair at a time. That isolates a single variable, the number of drugs considered at once, so any difference is the cascade and not a difference in underlying data. Comparing against a commercial product would confound the two.

## Run it

Needs Python 3.11 or newer. I ran all of this on 3.11 and on 3.13.

```bash
pip install -r requirements.txt
pytest -q                                   # 78 tests: calibration, the counted claims, the worked case, the reader, the endpoints
python evaluate.py [--cap N]                # the headline numbers, a few seconds
python evaluate_reader.py                   # the reader's four tests, under half a minute
python evaluate_reader.py --exclude-seen    # also scores only misspellings training never saw (needs requirements-train.txt)
uvicorn api.main:app --port 8000            # then open http://127.0.0.1:8000
```

The page takes a pasted list, shows what it read and how, and puts the pairwise view and the full-list view side by side with the same drugs in both. "Use a messy example" pastes the worked case as a person would write it, which is what both pictures above show.

To retrain the reader from its sources (about two and a half minutes, identical output):

```bash
pip install -r requirements-train.txt
python train_reader.py
```

Every push to `main` and every pull request runs the tests and both evaluations on GitHub, on 3.11 and 3.13: `.github/workflows/check.yml`.

## Layout

```
data/cyp_roles.csv            285 published roles for 205 drugs, from the FDA table
data/synonyms.csv             brand names that map onto those drugs
data/rxnorm_extract.json      branded drug names from RxNorm, as retrieved, for the reader
data/hand_aliases.csv         48 spellings RxNorm does not give, each with its reason
data/reader_model.json        the trained reader: dictionary, n-gram weights, network, thresholds
data/reader_dictionary.csv    the same dictionary, readable
data/english_words.txt.gz     the common-English word list the reader never fuzzy-matches
data/blind_med_lists.json     the 80 blind test lists and their answer keys
core/model.py                 the model: intervals, combination rules, cascade detection. No I/O
core/roles.py                 loading the table and resolving typed names
core/reader.py                reading a pasted list; standard library only
core/typos.py                 realistic misspellings, for training and testing
api/main.py                   four endpoints
web/index.html                one page, no build step
evaluate.py                   the exhaustive enumeration behind the headline numbers
evaluate_reader.py            the reader's tests; standard library only, except --exclude-seen
train_reader.py               builds the reader from its sources
Cascade_one_page.pdf          the one-page summary, as printed for the event on 3 November 2026
docs/                         the two pictures above, from a real run
tests/                        calibration, the counted claims, the worked case, the table, the reader, the endpoints
```

`core/model.py` performs no network or file access. It takes a drug list and a role table and returns findings, which is what makes the calibration test possible.

## What it does not do

- **It predicts exposure, not harm.** A 5.9x exposure change is not a clinical outcome. Whether that matters depends on the drug's therapeutic window, the dose, the patient's renal and hepatic function, their genotype, and timing, none of which this model has.
- **One enzyme at a time, reversible inhibition only.** No time-dependent inhibition, no transporters, no pharmacodynamic stacking (QT, serotonergic, bleeding, sedation). The original plan had a second detector for that stacking. It is deliberately absent: there is no source for it with the authority of the FDA table, and inventing one would undermine everything else here.
- **Only the FDA index list.** 205 drugs, chosen by the FDA as clinical index substrates and perpetrators. Common drugs are missing; the FDA says plainly that its tables are examples, not a complete list. A medicine the reader recognises as outside the table is reported as not covered. One it has never seen can be misread as a listed look-alike: on the blind lists, quinine was read as quinidine.
- **The role table was transcribed, and nothing here re-checks it against the FDA page.** `data/cyp_roles.csv` was read off the FDA tables by a model and reviewed by hand. The tests pin six well-known rows and check that the table is well formed, but a transcription error in the other 279 would survive. `GET /api/roles/{drug}` prints what the table says about one drug, with the link, so any row can be checked against the source.
- **Intervals are wide, and that is honest.** Class-level data cannot produce a precise number. The point estimate is the geometric mean of the interval and the interval is always shown beside it.
- **Combined induction has no settled rule.** Induction factors are multiplied and the assumption is printed on every affected finding.
- **The reader can be wrong, so every reading is shown.** On the blind lists it added two wrong drugs in 80 lists and missed eleven. It is weakest on abbreviations, first-letter misspellings and names outside its dictionary, and it almost never asks a question: none of the five genuinely ambiguous mentions got one. Check the highlighted readings before trusting the analysis. It does not know what a sentence means either; "stopped Zocor last month" still reads Zocor.
- **It is not validated against clinical outcomes.** The evaluation measures the model against the pairwise version of itself over published data. It does not show that any predicted cascade caused harm in a real patient.

## How it was built

I chose the problem and the event and directed the build. Claude (Anthropic) wrote the code: it extracted the FDA role table into `data/cyp_roles.csv`, derived the fm intervals from the class definitions, wrote `core/`, `api/`, `web/`, the evaluations and the tests, gathered the RxNorm and ClinCalc names through my browser, trained the reader, and wrote this README. Competitive rather than multiplicative combination, and intervals rather than point estimates, came out of working through the FDA definitions; the original project plan had specified the multiplicative form and a default fm of 0.5.

The 80 blind lists and their answer keys were written by a separate Claude agent from the FDA drug names alone, with no access to the reader or this repository. Another separate agent re-ran every evaluation and checked this README against the code; it found overstatements, among them "never guessed" and a baseline that compared unlike splitting, and that round added the stricter numbers, the windowed baseline and `--exclude-seen`. A later round, again by an agent that had not seen the work, reproduced every number on this page, including retraining the reader; it added the tests that pin the two rule fixes and the endpoints, and the measurement of how much the strong cap matters. The English word list, the exact-only habit words and the held-out-name training each came from a measured failure of the version before. No part of the model was copied from an existing interaction checker.

## Credits

Drug roles and class definitions: U.S. Food and Drug Administration, [For Healthcare Professionals: FDA's Examples of Drugs that Interact with CYP Enzymes and Transporter Systems](https://www.fda.gov/drugs/drug-interactions-labeling/healthcare-professionals-fdas-examples-drugs-interact-cyp-enzymes-and-transporter-systems): Table 1, "CYP Enzyme- and Transporter System-Based Clinical Substrates, Inhibitors, or Inducers", and Table 2, "Legend for Inhibitors, Inducers, and Substrates of CYP Enzymes"; retrieved 31 October 2026. The static mechanistic approach follows the modelling described in the FDA's in vitro drug interaction guidance; the implementation here is original.

Brand and ingredient names: RxNorm, U.S. National Library of Medicine, through the RxNav REST API, version of 2 November 2026. Most prescribed drugs: ClinCalc DrugStats, The Top 300 of 2024 (from the Medical Expenditure Panel Survey). Look-alike name pairs for testing: Institute for Safe Medication Practices, ISMP List of Confused Drug Names, 2024. English word frequencies: wordfreq by Robyn Speer; `data/english_words.txt.gz` is derived from wordfreq's data and is shared under its CC BY-SA 4.0 licence.
