# data/ (gitignored)

Nothing in this folder is committed except this file and each split's `split_ids.csv` and `meta.json`. The Kaggle terms and our app's postings keep the text out of the repo.

```
data/
├── raw/                          # utils.RAW_DIR; set ENTRYLEVEL_RAW_DIR to keep it elsewhere (e.g. /work on TALC)
│   ├── linkedin/                 # the Kaggle download: postings.csv, companies/, jobs/, mappings/
│   └── app_postings.csv          # the export of the 344 postings from our job-search app
├── splits/
│   └── v1/                       # written by notebook 00
│       ├── train.parquet         # job_id, text, text_unmasked, label, label_id, desc_hash
│       ├── val.parquet
│       ├── test.parquet
│       ├── split_ids.csv         # committed: job_id -> split
│       └── meta.json             # committed: settings, mask list, class counts
├── hand_labelled/
│   └── hand_labelled.parquet     # notebook 04: posting_id, text, text_unmasked, label, label_id
└── labelling/                    # sheets with posting text for the labellers and judges; share them privately
```

To rebuild a split, run notebook 00 with the same code. `save_splits()` refuses to write a split whose ids differ from the committed `split_ids.csv`.
