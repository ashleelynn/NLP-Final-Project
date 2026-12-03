"""Baseline: always answer that nothing changes. Needs no model and no GPU.

Run: python baseline_nochange.py
"""
import json, sys
from metrics import score_all, NO_CHANGE

for split in ("dev", "test"):
    rows = [json.loads(l) for l in open(f"data/{split}.jsonl")]
    res = score_all([NO_CHANGE] * len(rows), [r["target"] for r in rows])
    print(split, json.dumps(res))
