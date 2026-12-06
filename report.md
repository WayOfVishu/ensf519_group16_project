# Is It Really Entry-Level? Predicting Seniority from Job Posting Text

**ENSF 519.53 — Fall 2026 · Group 16** · Nic Boilard · Teresa Lavoie · Vihang Shah

**Abstract.** New graduates often meet "entry-level" postings that ask for years of experience. We ask how well a model can predict a job's seniority from the posting description alone, with the title removed and level words masked, and how often the text contradicts the recruiter's posted level. On 93,561 LinkedIn postings (2023–24) in four classes, fine-tuned DistilBERT reaches 0.719 macro-F1 on the held-out test set, ahead of a BiLSTM with attention trained from scratch (0.692) and a TF-IDF + logistic-regression baseline (0.676). On 50 postings we labelled ourselves, the ranking holds (0.669, 0.573, 0.631), but our own agreement is only moderate (Cohen's κ = 0.41), which caps what any model can show. Confident learning flags 19.4% of postings as likely mislabelled, including 15.3% of Internship/Entry postings whose text reads as a higher level; both of our judges confirmed 15 of 50 flags and none of 20 controls.

## 1. Introduction

A 2018 TalentWorks study of 95,363 postings found that 61% of full-time "entry-level" jobs asked for 3+ years of experience [1]. That figure is dated and industry-sourced. Our hypothetical client is a university career centre that wants to steer graduating students toward jobs they can realistically get, so it needs to know what a posting really asks for, not only how it is labelled.

**Task.** The *input* is a posting's description with the title removed and explicit level words replaced by `[LEVEL]`. The *output* is one of four seniority classes: Internship/Entry, Associate, Mid-Senior, or Director+. The *success metric* is macro-F1, because the classes are imbalanced (5% Director+) and accuracy would reward guessing the majority class [5]. We ask two questions. **RQ1:** how well can a model predict seniority from the description alone? **RQ2:** how often does the requirements text contradict the posted label?

**Main results.** DistilBERT is the best model on both test sets (0.719 LinkedIn test, 0.669 hand-labelled). The from-scratch BiLSTM beats the baseline on the LinkedIn test set but not on our labels. About one posting in five is flagged as mislabelled, and between 30% and 62% of the flags we checked were real errors, depending on whether both judges or either judge had to agree.

## 2. Background

We found no published benchmark for predicting seniority from posting text. Deep learning on job postings has mostly targeted skill extraction [2], where domain-adapted transformers beat general ones [3]. Closest to us, Saleem et al. [4] classify job *categories* from descriptions and compare classical models, LSTM/GRU, and BERT; we run the same baseline/RNN/transformer comparison for *seniority*, with the extra step of masking the label's own words. Our Model A follows the course's recurrent models with additive attention [11]; Model B fine-tunes DistilBERT [10], a distilled BERT that keeps most of its accuracy at 60% of the size. For RQ2 we use confident learning [6] (the cleanlab library), which estimates which labels disagree with a model's out-of-sample predictions more than the estimated noise rates allow.

## 3. Data

**Source and labels.** LinkedIn Job Postings (2023–24) by A. Koneru on Kaggle [7] (CC BY-SA 4.0): 123,849 postings, each with a description and a recruiter-chosen `formatted_experience_level` [8]. We keep the 94,440 with a level (76.3%) and merge the six levels into four classes: Internship + Entry level → Internship/Entry; Associate; Mid-Senior level; Director + Executive → Director+.

**Preprocessing.** We remove the title (it gives the answer away), decode HTML entities and strip tags, keep postings with at least 50 words after cleaning (99.2% kept) and those `langdetect` classifies as English (99.9% kept), leaving **93,561 postings**: 40.5% Internship/Entry, 10.4% Associate, 43.8% Mid-Senior, 5.3% Director+ (Table A1). Descriptions are long: the median is 667 DistilBERT tokens, and 68% exceed 512. We use no augmentation.

**Masking.** Nine level terms and their variants are replaced by `[LEVEL]`: *entry level, senior, junior, intern(ship), director, Sr., Jr., new grad(uate)*, and *mid-senior*. 29.2% of postings contain at least one mask, and Director+ postings average 2.0 masks against 0.4–0.6 for the other classes. The baseline's top features double as a leak audit (Table A3): it found "Mid-Senior level", the label's own name, surviving as "Mid-[LEVEL] level", so we added *mid-senior* and re-froze the split as v2. No other level word leaks, but executive titles ("vp", "chief") stay in the text on purpose, because they describe the job.

**Split without leakage.** 21.1% of postings share their description with another (often the same job in several cities). We hash a normalised description and split 80/10/10 with a stratified *group* split (scikit-learn `StratifiedGroupKFold`, seed 0), so duplicates never straddle train and test: 74,848 / 9,357 / 9,356 postings, with class shares equal across splits to within 0.01 points.

**Hand-labelled set.** We drew 60 postings from the **test split**, 15 per posted level, so that Associate and Director+ have enough rows. Each posting was labelled blind (masked text only) by two of us in rotating pairs, and the third broke ties. The 50 postings with a two-of-three majority form the set. The proposal planned to use 344 newer postings from our job-search app, but its populated database could not be recovered, so this set cannot test newer postings.

## 4. Methods

All three models read the same masked text and the same frozen split; the class-weighted loss uses scikit-learn's "balanced" weights from the training split. **Our own work:** the data pipeline, masking, split, both deep models' training loops, chunking, evaluation, the RQ2 pipeline, and all experiments, in the `entrylevel/` package and seven notebooks. **Reused:** the pretrained `distilbert-base-uncased` weights and tokenizer [10], cleanlab's `find_label_issues` [6], and scikit-learn's TF-IDF and logistic regression. Hyperparameters are in `configs/*.yaml`, and each run's config, scores, and history are logged to `results/runs/`.

**Baseline: TF-IDF + logistic regression.** Word 1–2-grams (`[LEVEL]` kept as one token), at most 50,000 features, minimum document frequency 2, sublinear term frequency; logistic regression with balanced class weights. We tune C ∈ {0.1, 0.3, 1, 3, 10} on validation (best: 10).

**Model A: BiLSTM + attention, trained from scratch.** A 30,000-word vocabulary (minimum frequency 2) built from the training split; 128-dimensional learned embeddings; one bidirectional LSTM layer with 128 units per direction; additive attention (a two-layer scorer, softmax over the time steps, padding masked) pooling the outputs into one 256-dimensional vector; dropout 0.3 and a linear classifier (4.1M parameters). Inputs are truncated to 512 words. Adam (learning rate 1e-3), batch 64, gradient clipping at 1.0, class-weighted cross-entropy, and early stopping on validation macro-F1 (patience 2, at most 15 epochs). The attention weights also show which words drive a prediction (Fig. A2).

**Model B: DistilBERT, fine-tuned.** `distilbert-base-uncased` with a classification head (67.0M parameters). `[LEVEL]` is added as a special token, with its embedding initialised at the mean of the pretrained embeddings, so the tokenizer cannot split it into word pieces. Postings are cut into consecutive 512-token chunks; every chunk is a training example with its posting's label, and at test time the chunk probabilities are averaged per posting. AdamW (learning rate 2e-5, weight decay 0.01), batch 16, 3 epochs with 10% linear warm-up, fp16, class-weighted cross-entropy. A 10% smoke run projected 0.5 h per epoch, under our 2 h limit, so no fallback was needed.

**Protocol.** Every choice (C, early stopping, epochs) uses validation only. Each final model is scored once on the LinkedIn test set and once on the hand-labelled set. We report macro-F1 over all four classes, per-class F1, and the confusion matrix. Each model was trained with one seed (0).

**Confident learning for RQ2.** We score all 93,561 postings: the question is about the dataset's labels, so every posting is in scope. 5-fold out-of-fold probabilities from the baseline (C = 10), with folds grouped by description hash, ensure that no posting is scored by a model that saw it or a duplicate. cleanlab's `find_label_issues` (`filter_by="prune_by_noise_rate"`) then flags postings whose label is unlikely given the model. As a second view, we repeat it with logistic regression on frozen DistilBERT [CLS] embeddings. Two of us judged 70 postings blind, without knowing which were flagged: 50 flagged (equal per posted level) and 20 unflagged controls, each judged `ok` or `mislabelled` against the posted level.

## 5. Experiments and Results

**RQ1.** Table 1 compares the three models. DistilBERT is best on both test sets and on every class of the LinkedIn test set. The BiLSTM beats the baseline on the LinkedIn test set (+1.6 points) at similar cost, but it falls 5.8 points *below* the baseline on our labels, the largest drop of the three. Associate is the hardest class everywhere (F1 0.48–0.58). Figure 1 shows the training curves: the BiLSTM's training loss keeps falling while its validation macro-F1 gains only 0.02 after epoch 8 and peaks at epoch 11 (0.676), the epoch early stopping keeps. DistilBERT is still improving after 3 epochs.

**Table 1. RQ1: macro-F1 on the two test sets, LinkedIn-test F1 per class, model size, and training time** (one seed; wall time on TALC: the baseline on CPU for all five values of C, the deep models on one GPU).

| Model | Parameters | Training time | Val | **LinkedIn test** | Entry | Assoc. | Mid-Sen. | Dir.+ | **Hand (50)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + LR (baseline) | 0.2M | 20 min | 0.673 | 0.676 | 0.805 | 0.507 | 0.756 | 0.638 | 0.631 |
| A: BiLSTM + attention (scratch) | 4.1M | 19 min (13 ep.) | 0.676 | 0.692 | 0.809 | 0.518 | 0.754 | 0.685 | 0.573 |
| B: DistilBERT (fine-tuned) | 67.0M | 97 min (3 ep.) | **0.714** | **0.719** | **0.828** | **0.574** | **0.785** | **0.690** | **0.669** |

![Figure 1. Training loss and validation macro-F1 per epoch. Stars mark the kept epoch; the dotted line is the baseline's validation macro-F1.](assets/f4_training_curves.png)

**Figure 1.** Training loss and validation macro-F1 per epoch for the deep models; stars mark the kept epoch, and the dotted line is the baseline's validation macro-F1.

**Errors.** DistilBERT's confusion matrix (Fig. A1) shows that most errors fall between *adjacent* levels: 430 Internship/Entry postings predicted Mid-Senior and 435 the other way, and 384 Mid-Senior postings predicted Associate. Only 51 of 9,356 test postings are confused between Internship/Entry and Director+. Associate has the lowest precision (50%), because it absorbs borderline postings from both neighbours.

**Human ceiling.** Our pairwise agreement on the 60 postings is κ = 0.41 (raw agreement 57%; per pair 0.51, 0.51, and 0.18). Our majority label matches the posted label for only 56% of the 50 final postings (κ = 0.41). DistilBERT agrees with our labels about as well as with the posted ones (0.669 against 0.719 macro-F1), so the remaining errors are close to the level of human disagreement. Director+ is the exception that is *easier* on our labels (0.84 against 0.69): executive titles make it clear to people and models alike, so the posted Director+ labels are the noisier side.

**Ablation (Table A2).** The baseline trained on *unmasked* text scores 0.679 test macro-F1 against 0.676 masked (0.629 against 0.631 on our labels). The level words add almost nothing beyond the rest of the text: only 29% of postings contain one, and those postings usually also state years and responsibilities. Masking therefore costs little, and our scores are not propped up by the label's own words. DistilBERT trained and scored on only the first 512 tokens does *better* on the LinkedIn data than chunk averaging (val 0.723, test 0.732, against 0.714 and 0.719; most of the gain is Director+, F1 0.74 against 0.69) in about half the training time (54 against 97 min), but worse on our labels (0.640 against 0.669, one or two of the 50 postings). Selected on validation, as our protocol requires, the first-512 variant would have been Model B; the ablation ran after the final models were fixed, so Table 1 keeps the planned chunk-averaged model and we report both.

**RQ2.** Confident learning flags 18,180 postings (**19.4%**) as likely mislabelled (Table 2). The share varies by posted level: 15.3% of Internship/Entry postings, all of them reading as a higher level; 30.0% of Associate; 20.1% of Mid-Senior, mostly reading lower; and 24.7% of Director+. The hand check supports the flags: both judges called 30% of flagged postings mislabelled and 0% of controls, and at least one judge did so for 62% against 40%. The judges' own agreement is low (κ = 0.28), so the true precision of the flags lies between those bounds. Our 50 hand labels tell the same story without cleanlab: we disagreed with the posted label most for Associate (54%) and Internship/Entry (50%), and least for Director+ (31%). The frozen [CLS] model is much weaker (OOF macro-F1 0.49 against 0.67) and flags 33.9%; 62% of the baseline's flags are among them (Jaccard 0.29), so the flagged share depends on the model and is best read as an estimate.

**Table 2. RQ2: share flagged by cleanlab, by posted level, and the hand check of flags against controls.**

| Posted level | Postings | Flagged | Read as higher | | Hand check (70) | Both judges: mislabelled | Either judge |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: |
| Internship/Entry | 37,856 | 15.3% | 15.3% | | Flagged (50) | 15 (30%) | 31 (62%) |
| Associate | 9,762 | 30.0% | 21.5% | | Controls (20) | 0 (0%) | 8 (40%) |
| Mid-Senior | 40,999 | 20.1% | 3.5% | | Judges' κ | 0.28 | |
| Director+ | 4,944 | 24.7% | 0% | | | | |

Typical confirmed flags quote the requirement directly: a posting labelled Internship/Entry that requires *"3+ years experience in data analysis, reporting, business intelligence or financial analysis"* (both judges: Associate), and one labelled Associate that requires *"7+ years Experience in customer success"* (both: Mid-Senior).

## 6. Discussion

**Why the models differ.** DistilBERT starts from pretrained language knowledge, so phrases such as "5+ years leading teams" carry meaning before training. Reading the whole posting is *not* what helps: the first 512 tokens do as well or better (§5), likely because the summary and requirements usually come first, while later chunks are benefits and equal-opportunity boilerplate that plain averaging weights equally. For the same reason, truncating the BiLSTM at 512 words (48% of postings are longer) is probably not its main weakness; it must learn everything from 75k postings. Its widening gap between training loss and validation F1 (Fig. 1) and its drop on our labels suggest that it learns dataset-specific cues that the posted labels reward but people do not, such as company boilerplate: the baseline's top Associate features include company names (Table A3). The baseline is strong because many cues are lexical ("10 years", "manager", "supervise").

**How to improve them.** Train several seeds to put error bars on the 1–3-point gaps; give the BiLSTM pretrained embeddings; replace plain chunk averaging with attention over chunks, so that boilerplate chunks can be ignored; add an explicit years-of-experience feature, the phrase our judges quoted most; and retrain after removing or down-weighting flagged labels, since about one label in five is suspect.

**Recommendation to the client.** The career centre should not treat the posted level as truth: in our hand check, posted Internship/Entry postings that require 3+ years were the most common confirmed error. We recommend using DistilBERT as a *screening flag*, not a label: for every posting labelled entry-level, show students a warning when the model predicts Associate or higher, together with the sentence that states the years required. The model's Internship/Entry F1 is 0.83 and most of its errors are one level off, so false alarms will mostly be borderline postings worth a second look. Associate predictions should not be shown as a label on their own (F1 0.57). The first-512-token variant scores as well on the LinkedIn test set at half the training cost, so the centre can use either.

**Limitations.** One seed per model, so small gaps may not be significant. The hand-labelled set has only 50 postings, comes from the same 2023–24 period as training (not newer postings, as planned), and excludes the 10 postings without a majority, which are likely the hardest ones; our labelling guide was never finalised, which probably lowered κ. Masking leaves traces: `[LEVEL]` itself and executive titles remain cues for Director+. Model B is the planned configuration, not the one validation favours (§5). The split groups duplicate descriptions but not companies, so company boilerplate can help on the test set. RQ2's flagged share depends on the scoring model, and the precision of the flags is only bounded (30–62%) by two judges who agree weakly.

## 7. Conclusion

From the description alone, with titles removed and level words masked, seniority is predictable but not cleanly: the best model, fine-tuned DistilBERT, reaches 0.719 macro-F1 on the LinkedIn test set and 0.669 on postings we labelled, and our own agreement (κ = 0.41) shows that the task is ambiguous even for people. The BiLSTM trained from scratch edges out the baseline on the posted labels but generalises worst to ours. Unmasking the level words gains the baseline only 0.3 points, so the signal lies in what a posting asks for, not in what it calls itself. For RQ2, about one posting in five has a label that its own text contradicts, and the most common confirmed case is the one that motivated the project: "entry-level" postings that ask for years of experience. The text should be read, not just the label.

---

## Response to Feedback

⟦To fill in from the TA's proposal feedback: for each item, what we changed and where the evidence is.⟧

| Feedback item | What we did | Evidence |
| --- | --- | --- |
| ⟦item⟧ | ⟦response⟧ | ⟦section, table, or file⟧ |

## Contribution Statement

⟦Confirm and edit; this follows the owners in our execution plan.⟧ **Nic Boilard:** data pipeline, cleaning, masking, and the frozen splits (notebook 00, `data.py`, `masking.py`); RQ2 with Vihang (notebook 05); hand labelling and the RQ2 hand check. **Teresa Lavoie:** scoring code, the baseline and leak audit (notebook 01), Model A (notebook 02, `bilstm.py`), the results notebook (06), the labelling guide, and report editing; hand labelling and the RQ2 hand check. **Vihang Shah:** Model B (notebook 03, `distilbert.py`), the RQ2 pipeline (notebook 05, `cleanlab_rq2.py`), the hand-labelled set (notebook 04), the TALC runs and ablations, hand labelling, and the first full draft of the report.

## AI-Use Statement

**Tool:** Anthropic's Claude (Opus 5.5) through Claude Code in VS Code [9].

**What it was used for** (Vihang's sessions, Dec 4–5): rewriting notebook 04 to sample the hand-labelled set from the test split when the app postings were unavailable; scripts that execute the notebooks on a local AMD GPU and on TALC (`slurm/notebook.sbatch`); diagnosing two ROCm problems (MIOpen failing on the LSTM backward pass; a slow path for 512-token batches of 64) and the workarounds in notebooks 02 and 05; the leak-audit analysis and notes in notebook 01; validating and cleaning the labelling sheets (removing blank rows and fixing one misspelled label); adding the training-curve figure, model-size table, ablation table, and Markdown export to notebook 06; updating the README and notebook notes; checking the project against the rubric; and drafting this report from our results. Representative prompts: *"tell me what I need to do on TALC right now … then start on notebook 04 code"*, *"run the actual notebooks 0x with our GPU venv"*, *"can you look into the notebook 01 leak audit notes?"*, *"check we have EVERYTHING now"*, and *"take care of everything else that's missing and/or a risk to our marks"*. ⟦Add earlier sessions (Oct–Nov, proposal ref [9]) and any AI use by Nic and Teresa.⟧

**How we checked it:** every number in this report comes from `results/` and traces to a logged run; we ran each notebook end to end, reviewed each code change before committing it, and made the judgement calls ourselves (dropping postings without a majority, not re-freezing the split after the December leak audit). The hand labels and the hand-check judgements are entirely our own.

## References

[1] K. Chakrabarti, "The science of the job search, part III: 61% of 'entry-level' jobs require 3+ years of experience," *NoDesk*, Apr. 3, 2018. Accessed: Nov. 4, 2026. [Online]. Available: https://nodesk.co/articles/the-science-of-the-job-search-part-iii-61-of-entry-level-jobs-require-3-years-of-experience/

[2] E. Senger, M. Zhang, R. van der Goot, and B. Plank, "Deep learning-based computational job market analysis: A survey on skill extraction and classification from job postings," in *Proc. First Workshop on NLP for Human Resources (NLP4HR 2024)*, St. Julian's, Malta, Mar. 2024, pp. 1–15, doi: 10.18653/v1/2024.nlp4hr-1.1.

[3] M. Zhang, K. N. Jensen, S. D. Sonniks, and B. Plank, "SkillSpan: Hard and soft skill extraction from English job postings," Apr. 2022, arXiv:2204.12811.

[4] H. Saleem, A. Saeed, M. Akram, A. Akhtar, and M. M. Saleem, "Predictive job category classification using deep learning and transformer approaches," *VAWKUM Trans. Comput. Sci.*, vol. 13, no. 2, pp. 50–64, 2025, doi: 10.21015/vtcs.v13i2.2170.

[5] K. Leung, "Micro, macro & weighted averages of F1 score, clearly explained," *Towards Data Science*, Jan. 4, 2022. Accessed: Nov. 4, 2026. [Online]. Available: https://towardsdatascience.com/micro-macro-weighted-averages-of-f1-score-clearly-explained-b603420b292f/

[6] C. G. Northcutt, L. Jiang, and I. L. Chuang, "Confident learning: Estimating uncertainty in dataset labels," *J. Artif. Intell. Res.*, vol. 70, pp. 1373–1411, 2021, arXiv:1911.00068.

[7] A. Koneru, "LinkedIn job postings (2023–2024)," Kaggle [Dataset], CC BY-SA 4.0. Accessed: Nov. 4, 2026. [Online]. Available: https://www.kaggle.com/datasets/arshkon/linkedin-job-postings

[8] ArshKA, "Database structure," *LinkedIn-Job-Scraper*, GitHub, Nov. 22, 2023. Accessed: Nov. 4, 2026. [Online]. Available: https://github.com/ArshKA/LinkedIn-Job-Scraper/blob/master/DatabaseStructure.md

[9] Anthropic, "Claude (Opus 5.5)," large language model, used through Claude Code in VS Code, Oct.–Dec. 2026. [Online]. Available: https://claude.ai

[10] V. Sanh, L. Debut, J. Chaumond, and T. Wolf, "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter," Oct. 2019, arXiv:1910.01108.

[11] D. Bahdanau, K. Cho, and Y. Bengio, "Neural machine translation by jointly learning to align and translate," in *Proc. ICLR*, 2015, arXiv:1409.0473.

Code, configs, logged runs, and the README: https://github.com/WayOfVishu/ensf519_group16_project

## Appendix (not required reading)

**Table A1. Class counts per split, before and after cleaning.**

| Class | Labelled (merged) | After cleaning | Train | Val | Test |
| --- | ---: | ---: | ---: | ---: | ---: |
| Internship/Entry | 38,157 | 37,856 | 30,284 | 3,786 | 3,786 |
| Associate | 9,826 | 9,762 | 7,810 | 976 | 976 |
| Mid-Senior | 41,489 | 40,999 | 32,799 | 4,100 | 4,100 |
| Director+ | 4,968 | 4,944 | 3,955 | 495 | 494 |
| **Total** | **94,440** | **93,561** | **74,848** | **9,357** | **9,356** |

**Table A2. Ablations** (one setting changed per pair; seed 0; each scored once on both test sets; from notebook 06, section 4d).

| Run | Val | LinkedIn test | Hand (50) | Training time |
| --- | ---: | ---: | ---: | ---: |
| Baseline, masked text (Table 1) | 0.673 | 0.676 | 0.631 | 20 min |
| Baseline, unmasked text | 0.676 | 0.679 | 0.629 | 19 min |
| DistilBERT, all chunks, averaged (Table 1) | 0.714 | 0.719 | 0.669 | 97 min |
| DistilBERT, first 512 tokens only | 0.723 | 0.732 | 0.640 | 54 min |

![Figure A1. Confusion matrix of DistilBERT on the LinkedIn test set (rows: posted label).](assets/f1_confusion_matrix.png)

**Figure A1.** Confusion matrix of DistilBERT on the LinkedIn test set (rows: posted label).

**Table A3. Baseline top 10 features per class after masking (leak audit; full top 30 in `results/f3_top_features_v2.csv`).**

| Rank | Internship/Entry | Associate | Mid-Senior | Director+ |
| ---: | --- | --- | --- | --- |
| 1 | coordinator | associate | manager | [level] |
| 2 | responsibilities | specialist | supervisor | [level] of |
| 3 | specialist | astrazeneca | manager is | 10 years |
| 4 | technician | is volunteer | rn | chief |
| 5 | lpn | volunteermatch | consultant | [level] will |
| 6 | qualifications | volunteermatch in | as [level] | general manager |
| 7 | an [level] | opportunity provided | seeking [level] | leadership |
| 8 | clerk | by volunteermatch | account executive | [level] is |
| 9 | assistant | company description | manager will | controller |
| 10 | engineer | volunteer opportunity | supervise | team of |

![Figure A2. BiLSTM attention on a posting labelled Director+: the 20 words with the highest weight.](assets/bilstm_attention_3.png)

**Figure A2.** BiLSTM attention on a posting labelled Director+: the 20 words with the highest weight ("manager", "leadership", "years", "seasoned").
