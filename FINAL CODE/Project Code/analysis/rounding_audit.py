"""Find printed one-decimal scores that differ from the correctly rounded full-precision value.
The saved metrics hold two decimals and the summary prints one, so a value such as 54.947 is saved as 54.95 and printed as 55.0.

Usage: python rounding_audit.py <folder with metrics.py> <runs folder> [<runs folder> ...]"""
import json
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _load import read_preds, preds_path
sys.path.insert(0, sys.argv[1])
import metrics
metrics.round = lambda x, n=None: x           # full precision inside metrics.py
KEYS = ("exact_precision", "exact_recall", "exact_f1", "id_free_precision", "id_free_recall", "id_free_f1", "balanced_acc",
        "recall_changing", "recall_unchanged")
bad, total = [], 0
for folder in sys.argv[2:]:
    for run in sorted(os.listdir(folder)):
        for suf in ("", "_test"):
            if not os.path.isdir(f"{folder}/{run}") or preds_path(folder, run, "test" if suf else "dev") is None:
                continue
            rows = read_preds(folder, run, "test" if suf else "dev")
            for r in rows:
                r["target"] = r["gold"]
            saved = json.load(open(f"{folder}/{run}/metrics{suf}.json"))
            preds = [r["pred"] for r in rows]
            true = {"overall": {"all": metrics.score_all(preds, [r["gold"] for r in rows])}, **metrics.breakdowns(rows, preds)}
            old = {"overall": {"all": saved["scores"]}, **saved["breakdowns"]}
            for grp in true:
                for k in true[grp]:
                    for key in KEYS:
                        t, o = true[grp][k].get(key), old[grp][k].get(key)
                        if t is None or o is None:
                            continue
                        total += 1
                        assert abs(t - o) < 0.0051, (run, suf, grp, k, key, t, o)
                        if f"{o:.1f}" != f"{t:.1f}":
                            bad.append((run + suf, grp, k, key, f"{o:.1f}", f"{t:.3f}", f"{t:.1f}"))
print("cells checked:", total, "| printed value differs from the correctly rounded one:", len(bad))
for b in bad:
    print("  %-22s %-24s %-9s %-18s printed %s  true %s -> %s" % b)
