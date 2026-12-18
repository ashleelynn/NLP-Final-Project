"""Checks of statements in the report against the saved predictions: precision and recall per list
(empty-list "None" entries left out), scores and "no change" counts on located and fallback actions,
cut pages against the rest, and the settings of each run.

Usage: python report_checks.py <folder with metrics.py> <part 1 runs folder> <part 2 runs folder>"""
import sys, json, re
from collections import Counter
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _load import read_preds, preds_path
sys.path.insert(0, sys.argv[1])
from metrics import parse, SECTIONS, exact_prf, id_free_prf, is_no_change
R1, R2 = sys.argv[2], sys.argv[3]
def load(p): return [json.loads(l) for l in open(p)]
e1 = read_preds(R1, "e1_full", "dev")
strip = lambda x: re.sub(r"^\[\d+\]\s*", "", x)

print("C. per-section micro P/R for E1 on dev (ID-free)")
for label, rows, drop_none in [("all 531, None counted as an item (old)", e1, False),
                               ("all 531, None lines dropped", e1, True),
                               ("482 changing, None lines dropped", [p for p in e1 if not p["no_change"]], True)]:
    print(" ", label)
    for s in SECTIONS:
        tp = npd = ng = 0
        for p in rows:
            a, b = parse(p["pred"])[s], parse(p["gold"])[s]
            if drop_none:
                a = [x for x in a if x != "None"]; b = [x for x in b if x != "None"]
            ca, cb = Counter(map(strip, a)), Counter(map(strip, b))
            tp += sum((ca & cb).values()); npd += sum(ca.values()); ng += sum(cb.values())
        print(f"    {s:14s} P {100*tp/npd:5.1f}  R {100*tp/ng:5.1f}  tp {tp} pred {npd} gold {ng}")
    # all sections pooled
    tp = npd = ng = 0
    for p in rows:
        for s in SECTIONS:
            a, b = parse(p["pred"])[s], parse(p["gold"])[s]
            if drop_none:
                a = [x for x in a if x != "None"]; b = [x for x in b if x != "None"]
            ca, cb = Counter(map(strip, a)), Counter(map(strip, b))
            tp += sum((ca & cb).values()); npd += sum(ca.values()); ng += sum(cb.values())
    print(f"    {'pooled':14s} P {100*tp/npd:5.1f}  R {100*tp/ng:5.1f}  tp {tp} pred {npd} gold {ng}")

def full(p): return exact_prf(p["pred"], p["gold"])[2], id_free_prf(p["pred"], p["gold"])[2]
def mean(rows, k=0): return 100 * sum(full(p)[k] for p in rows) / len(rows) if rows else float("nan")

print("\nD. located vs fallback, dev: exact F1 / ID-free F1, and share predicted 'no change'")
for r in ["e2_none", "e2_window5", "e2_window25", "e1_full", "e3_big_window25", "e3_big_full"]:
    rows = read_preds(R1, r, "dev")
    lo = [p for p in rows if p["located"]]; fb = [p for p in rows if not p["located"]]
    print(f"  {r:16s} located n={len(lo)} {mean(lo):5.1f}/{mean(lo,1):5.1f} | fallback n={len(fb)} {mean(fb):5.1f}/{mean(fb,1):5.1f}"
          f" | pred no-change: located {sum(is_no_change(p['pred']) for p in lo)}, fallback {sum(is_no_change(p['pred']) for p in fb)}")
print("  true no-change: located", sum(p["no_change"] for p in e1 if p["located"]), "fallback", sum(p["no_change"] for p in e1 if not p["located"]))

print("\nG. pages cut to fit 2,048 tokens (E1, dev)")
cut = [p for p in e1 if p["page_cut"]]; unc = [p for p in e1 if not p["page_cut"]]
for name, rows in [("cut", cut), ("not cut", unc)]:
    sh = [p for p in rows if not p["long_answer"]]
    print(f"  {name:8s} n={len(rows)} long answers={sum(p['long_answer'] for p in rows)} F1 {mean(rows):5.1f} | short answers only: n={len(sh)} F1 {mean(sh):5.1f} ID-free {mean(sh,1):5.1f}"
          f" | located {sum(p['located'] for p in rows)} | sites {dict(Counter(p['site'] for p in rows))}")
print("  action types cut:", dict(Counter(p["action_type"] for p in cut)))
print("  mean gold items, short answers: cut", round(sum(p["n_items"] for p in cut if not p["long_answer"]) / max(1, sum(not p["long_answer"] for p in cut)), 1),
      "not cut", round(sum(p["n_items"] for p in unc if not p["long_answer"]) / sum(not p["long_answer"] for p in unc), 1))

print("\nF. settings of each run (from metrics.json)")
import os
for base in (R1, R2):
    for r in sorted(os.listdir(base)):
        f = f"{base}/{r}/metrics.json"
        if not os.path.exists(f): continue
        m = json.load(open(f)); a = m.get("args", {})
        keys = [k for k in a if any(t in k for t in ("max", "len", "target", "new_tok", "rationale", "cot", "frac", "holdout", "extra", "window", "epochs"))]
        print(f"  {r:18s}", {k: a[k] for k in keys}, "|", {k: v for k, v in m.items() if k in ("note",)} )
        ev = m.get("eval", {})
        print(f"  {'':18s} eval keys:", {k: ev[k] for k in ev if not isinstance(ev[k], (dict, list))})
