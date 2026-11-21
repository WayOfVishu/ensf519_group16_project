# Is It Really Entry-Level? Predicting Seniority from Job Posting Text

**ENSF 519.53 — Fall 2026 · Group 16**

Nic Boilard · Teresa Lavoie · Vihang Shah

> **Draft.** Every number comes from `06_results_and_figures.ipynb` and must trace to a row in `results/runs.csv`. Figures go in `assets/`. Export to PDF and upload to D2L by **Thu Dec 3** (deadline Fri Dec 4, 11:59 PM).
>
> Before the final pass:
>
> - [ ] Rubric and length limit: _unknown, check D2L_
> - [ ] Ref [5] is the Towards Data Science F1 article, but the proposal cites [5] for DistilBERT. Add Sanh et al. 2019 (arXiv:1910.01108) as its own reference, and cite the F1 article where macro-F1 is introduced.
> - [ ] Proposal Table 1 lists "Preprocessing" and "Pre-processing" as two rows with the same content. Merge them.
> - [ ] Number the tables and figures in order of appearance (the T/F codes below are the execution plan's).

## 1. Problem and motivation

_From proposal §1, updated._ New grads see "entry-level" postings that ask for years of experience; the 2018 TalentWorks study found 61% of full-time "entry-level" jobs asked for 3+ years [1]. Hypothetical client: a university career centre.

- **RQ1:** How well can a model predict a job's seniority from the posting description alone?
- **RQ2:** How often does the requirements text contradict the posted label?

## 2. Related work

_From proposal §2._

## 3. Data

_Source and licence; label coverage (N of M postings labelled); the merge to 4 classes; cleaning and the length cut-off; the final masking list; the stratified group split (version, seed); the hand-labelled set (how the ~100 were picked, the labelling guide)._

**T1. Class counts per split, before and after cleaning.**

| Class | Labelled | After cleaning | Train | Val | Test |
| --- | ---: | ---: | ---: | ---: | ---: |
| Internship/Entry | | | | | |
| Associate | | | | | |
| Mid-Senior | | | | | |
| Director+ | | | | | |
| **Total** | | | | | |

## 4. Methods

### 4.1 Baseline: TF-IDF + logistic regression

_Word 1–2 grams, max features, class weights, C tuned on validation._

**F3. Baseline top features per class after masking (leak audit).**

### 4.2 Model A: BiLSTM + attention

_Learned embeddings, sizes, Adam, class-weighted cross-entropy, early stopping on validation macro-F1._

### 4.3 Model B: DistilBERT

_`distilbert-base-uncased`, `[LEVEL]` as a special token, 512-token chunks and how predictions are averaged, learning rate, epochs, warmup, fp16, batch size; smoke-run timing and any fallback._

### 4.4 Training and evaluation protocol

_Seeds, tuning on validation only, each test set scored once per final model, macro-F1 as the main metric (cite the F1 article here), and how a class missing from the hand-labelled set is handled._

### 4.5 Confident learning for RQ2

_Which postings are scored, 5-fold OOF probabilities with folds grouped by duplicate description, cleanlab's `find_label_issues` settings, the second model and the overlap measure, the hand-check protocol (50 flagged stratified by posted label + 20 controls, two blind judges)._

## 5. Results: RQ1

**T2. Macro-F1 and per-class F1 on the two test sets (mean over seeds).**

| Model | Test set | Macro-F1 | Internship/Entry | Associate | Mid-Senior | Director+ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + LR | LinkedIn test | | | | | |
| Model A: BiLSTM + attention | LinkedIn test | | | | | |
| Model B: DistilBERT | LinkedIn test | | | | | |
| TF-IDF + LR | Hand-labelled | | | | | |
| Model A: BiLSTM + attention | Hand-labelled | | | | | |
| Model B: DistilBERT | Hand-labelled | | | | | |

**F1. Confusion matrix of the best model on the LinkedIn test set.**

![Confusion matrix of the best model on the LinkedIn test set](assets/f1_confusion_matrix.png)

**T3. Our agreement beside the best model on the hand-labelled set.**

| Cohen's κ (labellers) | Raw agreement | Best model macro-F1 | Postings |
| ---: | ---: | ---: | ---: |
| | | | |

_Ablations, if run: masked vs unmasked baseline; first 512 tokens vs chunk averaging._

## 6. Results: RQ2

**F2. Share of postings flagged as mislabelled, by posted label.**

![Share of postings flagged as mislabelled, by posted label](assets/f2_flagged_share.png)

> Of postings labelled Internship/Entry, **X%** read as Associate or higher, and we agreed with **Y of 50** hand-checked flags.

_Compare X with TalentWorks' 61% (they measure different things). Overlap between the two models' flagged sets._

**T4. Hand check of 50 flagged postings and 20 controls.**

| | Postings | Both judges: mislabelled | Either judge: mislabelled |
| --- | ---: | ---: | ---: |
| Flagged | 50 | | |
| Control | 20 | | |

_Three quoted examples._

## 7. Discussion

- What the confusions mean for the career-centre client
- Limits: drift between 2023–24 postings and today's, noisy recruiter labels, level cues the mask missed, the size of the hand-labelled set

## 8. Conclusion

## References

_[1]–[9] from the proposal, with [5] fixed, plus:_

- V. Sanh, L. Debut, J. Chaumond, and T. Wolf, "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter," Oct. 2019, arXiv:1910.01108.

## AI-use disclosure

_Kept from proposal ref [9], updated for the project work._
