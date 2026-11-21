"""Run one config end to end and log it to results/runs.csv (provided).

From the project root:

    python -m entrylevel.run configs/baseline.yaml                # dev run: scores val only
    python -m entrylevel.run configs/baseline.yaml --final        # also scores both test sets
    python -m entrylevel.run configs/distilbert.yaml --seed 1 --final
    python -m entrylevel.run configs/distilbert_smoke.yaml        # 10% of train, 1 epoch: timing
    python -m entrylevel.run configs/rq2_oof_baseline.yaml        # RQ2: k-fold OOF + cleanlab
    python -m entrylevel.run --score-hand RUN_ID                  # score a final run on the
                                                                  # hand-labelled set once it exists

Use --final once per final model: tune on validation, and never pick a
checkpoint by its test score. On TALC, submit the same command through
slurm/gpu.sbatch or slurm/cpu.sbatch.
"""

import argparse
import importlib
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, evaluate, utils

MODEL_MODULES = {
    "baseline": "entrylevel.baseline",
    "bilstm": "entrylevel.bilstm",
    "distilbert": "entrylevel.distilbert",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m entrylevel.run",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("config", nargs="?", help="a YAML config in configs/")
    parser.add_argument("--seed", type=int, help="override the config's seed")
    parser.add_argument("--final", action="store_true",
                        help="also score the LinkedIn test set and the hand-labelled set")
    parser.add_argument("--train-fraction", type=float,
                        help="train on a stratified fraction of the training split")
    parser.add_argument("--split-version", help="override the config's split version")
    parser.add_argument("--notes", default="", help="free text for the notes column of runs.csv")
    parser.add_argument("--score-hand", metavar="RUN_ID",
                        help="score an existing final run on the hand-labelled set")
    args = parser.parse_args(argv)
    if bool(args.config) == bool(args.score_hand):
        parser.error("give either a config or --score-hand RUN_ID")
    return args


def stratified_fraction(df, fraction, seed):
    """Return a stratified random fraction of df (by label_id)."""
    if fraction >= 1:
        return df
    return (
        df.groupby("label_id", group_keys=False)
        .sample(frac=fraction, random_state=seed)
        .reset_index(drop=True)
    )


def select_text(df, config):
    """Make the config's text_column (e.g. text_unmasked for the ablation) the "text" column."""
    column = config.get("text_column", "text")
    return df if column == "text" else df.assign(text=df[column])


def load_texts(split, config):
    return select_text(data.load_split(split, config["split_version"]), config)


def get_device(config):
    return None if config["model"] == "baseline" else utils.get_device()


def predict_and_score(module, model, df, config, device, run_dir, name):
    probs = module.predict_proba(model, df["text"].tolist(), config, device)
    if probs is None:
        raise NotImplementedError(f"{module.__name__}.predict_proba() returned None: finish it first")
    np.save(run_dir / f"probs_{name}.npy", probs)
    scores = evaluate.evaluate_probs(df["label_id"].to_numpy(), probs)
    if scores is None:
        raise NotImplementedError("evaluate.evaluate_probs() returned None: finish it first")
    print(f"  {name}: macro-F1 {scores['macro_f1']:.4f} (n = {len(df):,})")
    return scores


def run_train(config, run_id, run_dir, final):
    module = importlib.import_module(MODEL_MODULES[config["model"]])
    device = get_device(config)
    train_df = stratified_fraction(load_texts("train", config), config["train_fraction"], config["seed"])
    val_df = load_texts("val", config)
    print(f"[{run_id}] train {len(train_df):,}, val {len(val_df):,}, device {device}")

    model, info = module.fit(config, train_df, val_df, device=device, run_dir=run_dir)
    if model is None:
        raise NotImplementedError(f"{module.__name__}.fit() returned None: finish it first")
    module.save_bundle(model, run_dir)

    eval_sets = {"val": val_df}
    if final:
        eval_sets["test"] = load_texts("test", config)
        hand = data.load_hand_labelled()
        if hand is None:
            print("  No hand-labelled set yet (notebook 04); add it later with --score-hand.")
        else:
            eval_sets["hand"] = select_text(hand, config)
    scores = {name: predict_and_score(module, model, df, config, device, run_dir, name)
              for name, df in eval_sets.items()}
    return scores, info or {}, ""


def run_oof(config, run_id, run_dir):
    from . import cleanlab_rq2

    module = importlib.import_module(MODEL_MODULES[config["model"]])
    device = get_device(config)
    splits = config.get("oof_splits", list(data.SPLITS))
    df = pd.concat([load_texts(split, config) for split in splits], ignore_index=True)
    print(f"[{run_id}] {config['k_folds']}-fold OOF on {', '.join(splits)}: {len(df):,} postings")

    oof = cleanlab_rq2.out_of_fold_probs(module, config, df, k=config["k_folds"],
                                         seed=config["seed"], device=device)
    if oof is None:
        raise NotImplementedError("cleanlab_rq2.out_of_fold_probs() returned None: finish it first")
    np.save(run_dir / "oof_probs.npy", oof)
    df[["job_id", "label_id"]].to_csv(run_dir / "oof_index.csv", index=False)

    labels = df["label_id"].to_numpy()
    issues = cleanlab_rq2.find_issues(labels, oof)
    rq2_dir = utils.RESULTS_DIR / "rq2"
    rq2_dir.mkdir(parents=True, exist_ok=True)
    cleanlab_rq2.issue_table(df, oof, issues).to_csv(rq2_dir / f"{run_id}_issues.csv", index=False)
    by_label = cleanlab_rq2.flagged_share_by_label(df, oof, issues)
    by_label.to_csv(rq2_dir / f"{run_id}_f2.csv")

    oof_scores = evaluate.evaluate_probs(labels, oof)
    flagged_share = float(np.mean(issues))
    print(f"  OOF macro-F1 {oof_scores['macro_f1']:.4f}; flagged {flagged_share:.1%}")
    scores = {
        "oof": oof_scores,
        "flagged_share": flagged_share,
        "by_label": by_label.reset_index(names="posted_label").to_dict(orient="records"),
    }
    note = f"OOF k={config['k_folds']}: macro-F1 {oof_scores['macro_f1']:.3f}, flagged {flagged_share:.1%}"
    return scores, {}, note


def score_hand(run_id):
    """Score an existing final run on the hand-labelled set and fill in hand_macro_f1."""
    details = utils.load_run_details(run_id)
    config = details["config"]
    if not details.get("final"):
        raise SystemExit(f"{run_id} is not a final run: the hand-labelled set is a test set.")
    if "hand" in details.get("scores", {}):
        raise SystemExit(f"{run_id} already has a hand-labelled score.")
    hand = data.load_hand_labelled()
    if hand is None:
        raise SystemExit("No hand-labelled set yet: run notebook 04 first.")

    module = importlib.import_module(MODEL_MODULES[config["model"]])
    device = get_device(config)
    run_dir = utils.OUTPUTS_DIR / run_id
    model = module.load_bundle(run_dir, device)
    scores = predict_and_score(module, model, select_text(hand, config), config, device, run_dir, "hand")
    utils.update_run(run_id, {"hand_macro_f1": scores["macro_f1"]}, scores={"hand": scores})
    print(f"Updated {run_id} in results/runs.csv")


def main(argv=None):
    args = parse_args(argv)
    if args.score_hand:
        score_hand(args.score_hand)
        return

    config = utils.load_config(args.config, seed=args.seed, train_fraction=args.train_fraction,
                               split_version=args.split_version)
    config.setdefault("task", "train")
    config.setdefault("seed", 0)
    config.setdefault("split_version", data.SPLIT_VERSION)
    config.setdefault("train_fraction", 1.0)
    if config.get("model") not in MODEL_MODULES:
        raise SystemExit(f"Unknown model {config.get('model')!r}; expected one of {sorted(MODEL_MODULES)}")
    if config["task"] not in ("train", "oof"):
        raise SystemExit(f"Unknown task {config['task']!r}; expected 'train' or 'oof'")
    if config["task"] == "oof" and args.final:
        raise SystemExit("--final does not apply to OOF runs")

    utils.set_seed(config["seed"])
    run_id = utils.new_run_id(Path(config["config_path"]).stem, config["seed"])
    run_dir = utils.run_dir_for(run_id)
    started = datetime.now().isoformat(timespec="seconds")

    with utils.Timer() as timer:
        if config["task"] == "train":
            scores, info, note = run_train(config, run_id, run_dir, args.final)
        else:
            scores, info, note = run_oof(config, run_id, run_dir)

    row = {
        "run_id": run_id,
        "timestamp": started,
        "model": config["model"],
        "task": config["task"],
        "config": config["config_path"],
        "seed": config["seed"],
        "split_version": config["split_version"],
        "train_fraction": config["train_fraction"],
        "val_macro_f1": scores.get("val", {}).get("macro_f1"),
        "test_macro_f1": scores.get("test", {}).get("macro_f1"),
        "hand_macro_f1": scores.get("hand", {}).get("macro_f1"),
        "wall_time_min": timer.minutes,
        "git_commit": utils.git_commit(),
        "notes": "; ".join(part for part in (note, args.notes) if part),
    }
    details = {"config": config, "final": args.final, "scores": scores, "info": info}
    json_path = utils.log_run(row, details)
    print(f"Logged {run_id} to results/runs.csv and {json_path.relative_to(utils.PROJECT_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
