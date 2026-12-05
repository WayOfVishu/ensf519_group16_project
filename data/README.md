# data/ (gitignored)

Nothing in this folder is committed except this file and each split's `split_ids.csv` and `meta.json`. The data files (Kaggle download, splits, labelling sheets) stay out of the repo.

```
data/
├── raw/                          # utils.RAW_DIR; set ENTRYLEVEL_RAW_DIR to keep it elsewhere (e.g. /work on TALC)
│   └── linkedin/                 # the Kaggle download: postings.csv, companies/, jobs/, mappings/
├── splits/
│   ├── v1/                       # superseded (Dec 3): only split_ids.csv and meta.json are kept
│   └── v2/                       # the final split, written by notebook 00
│       ├── train.parquet         # job_id, text, text_unmasked, label, label_id, desc_hash
│       ├── val.parquet
│       ├── test.parquet
│       ├── split_ids.csv         # committed: job_id -> split
│       └── meta.json             # committed: settings, mask list, class counts
├── hand_labelled/
│   └── hand_labelled.parquet     # notebook 04: the 50 final postings (posting_id, text, text_unmasked, label, label_id)
└── labelling/                    # sheets with posting text for the labellers and judges; share them privately
    ├── picked.parquet            #   notebook 04: the 60 picked test postings, with the posted label (never on a sheet)
    ├── sheet_<name>.csv          #   notebook 04: blind labelling sheets, 40 postings each
    ├── tiebreak_<name>.csv       #   notebook 04: the disagreements, for the third labeller
    ├── hand_check_<name>.csv     #   notebook 05: the 70-posting RQ2 hand check, one per judge
    └── hand_check_key.csv        #   notebook 05: which hand-check postings were flagged (keep from the judges)
```

To rebuild a split, run notebook 00 with the same code. `save_splits()` refuses to write a split whose ids differ from the committed `split_ids.csv`.
