"""Shared file reading for the analysis scripts.

Prediction files exist under two layouts:
  a fresh runs folder written by run_model.py:   <run>/preds.jsonl,        <run>/preds_test.jsonl
  the results folders of the project repository: <run>/preds_dev.jsonl.gz, <run>/preds_test.jsonl.gz
read_preds() accepts either."""
import gzip, json, os


def preds_path(folder, run, split="dev"):
    names = ("preds.jsonl", "preds_dev.jsonl", "preds_dev.jsonl.gz") if split == "dev" else ("preds_test.jsonl", "preds_test.jsonl.gz")
    for n in names:
        p = os.path.join(folder, run, n)
        if os.path.exists(p):
            return p
    return None


def read_preds(folder, run, split="dev"):
    p = preds_path(folder, run, split)
    if p is None:
        raise FileNotFoundError(f"no {split} predictions for run {run} in {folder}")
    with (gzip.open(p, "rt") if p.endswith(".gz") else open(p)) as f:
        return [json.loads(line) for line in f]
