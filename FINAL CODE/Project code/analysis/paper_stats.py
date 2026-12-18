import sys, json, os, statistics as st
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _load import read_preds
from metrics import is_no_change, parse, SECTIONS, exact_prf, id_free_prf
R = sys.argv[1] if len(sys.argv) > 1 else "../runs"
runs = ["b_zeroshot", "b_twoshot", "e1_full", "e2_window25", "e2_window5", "e2_none", "e3_big_window25", "e3_big_full"]
P = {r: read_preds(R, r, "dev") for r in runs}
e1 = P["e1_full"]
n = len(e1)
print("dev n", n, "| fallback", sum(not p["located"] for p in e1), "| long", sum(p["long_answer"] for p in e1), "| no_change gold", sum(p["no_change"] for p in e1),
      "| answer seen", sum(p["answer_seen"] for p in e1))
from collections import Counter
print("fallback action types:", Counter(p["action_type"] for p in e1 if not p["located"]))
print("located action types:", Counter(p["action_type"] for p in e1 if p["located"]))
print("long answers by action type:", Counter(p["action_type"] for p in e1 if p["long_answer"]), "| by site:", Counter(p["site"] for p in e1 if p["long_answer"]))
print("long answers located:", Counter(p["located"] for p in e1 if p["long_answer"]))
print("items per gold answer: median", st.median(p["n_items"] for p in e1), "mean", round(st.mean(p["n_items"] for p in e1), 1), "| long median", st.median(p["n_items"] for p in e1 if p["long_answer"]))
print("fallback gold no_change:", sum(p["no_change"] for p in e1 if not p["located"]), "of", sum(not p["located"] for p in e1))
print()
print("run: pred no-change among fallback (68) | among changing fallback | among located changing | cut pages n, F1 cut / uncut")
for r in runs:
    rows = P[r]
    fb = [p for p in rows if not p["located"]]
    fbch = [p for p in fb if not p["no_change"]]
    loch = [p for p in rows if p["located"] and not p["no_change"]]
    cut = [p for p in rows if p["page_cut"]]; unc = [p for p in rows if not p["page_cut"]]
    m = lambda xs, k="exact_f1": round(100 * sum(x[k] for x in xs) / max(len(xs), 1), 1)
    print(f"{r:16s} {sum(is_no_change(p['pred']) for p in fb):3d}/68 | {sum(is_no_change(p['pred']) for p in fbch):3d}/{len(fbch)} | {sum(is_no_change(p['pred']) for p in loch):3d}/{len(loch)} | cut {len(cut)}: {m(cut)} / {m(unc)} | capped {sum(p['hit_token_cap'] for p in rows)}")
# same subsets, E1's cut pages scored under each run
cutu = {p["uid"] for p in e1 if p["page_cut"]}
print("\nE1-cut pages (n=%d): F1 by run; and long share among them %d" % (len(cutu), sum(p["long_answer"] for p in e1 if p["uid"] in cutu)))
for r in runs[2:]:
    a = [p for p in P[r] if p["uid"] in cutu]; b = [p for p in P[r] if p["uid"] not in cutu]
    print(f"  {r:16s} cut {100*sum(x['exact_f1'] for x in a)/len(a):5.1f} idfree {100*sum(x['id_free_f1'] for x in a)/len(a):5.1f} | not cut {100*sum(x['exact_f1'] for x in b)/len(b):5.1f} idfree {100*sum(x['id_free_f1'] for x in b)/len(b):5.1f}")
# automatic error breakdown for E1 and others
print("\nautomatic outcome breakdown (dev, 531):")
for r in runs[2:]:
    c = Counter()
    for p in P[r]:
        pn = is_no_change(p["pred"])
        if p["exact_f1"] == 1: c["exact"] += 1
        elif p["id_free_f1"] == 1: c["ids_only"] += 1
        elif pn and not p["no_change"]: c["false_no_change"] += 1
        elif p["no_change"] and not pn: c["false_change"] += 1
        elif p["id_free_f1"] == 0: c["nothing_right"] += 1
        else: c["partly_right"] += 1
    print(f"  {r:16s}", dict(c))
# false no-change details for E1
fn = [p for p in e1 if is_no_change(p["pred"]) and not p["no_change"]]
print("\nE1 false no-change:", len(fn), "long", sum(p["long_answer"] for p in fn), "fallback", sum(not p["located"] for p in fn), "both", sum(p["long_answer"] and not p["located"] for p in fn),
      "neither", sum((not p["long_answer"]) and p["located"] for p in fn), Counter(p["action_type"] for p in fn))
# over/under generation for E1 on non-exact, changing
import re
def items(t): 
    d = parse(t); return sum(len([x for x in d[s] if x != "None"]) for s in SECTIONS)
ch = [p for p in e1 if not p["no_change"]]
print("E1 on changing transitions: mean gold items", round(st.mean(p["n_items"] for p in ch), 1), "mean pred items", round(st.mean(items(p["pred"]) for p in ch), 1),
      "| pred fewer:", sum(items(p["pred"]) < p["n_items"] for p in ch), "more:", sum(items(p["pred"]) > p["n_items"] for p in ch), "equal:", sum(items(p["pred"]) == p["n_items"] for p in ch))
# per-section precision and recall (ID-free, counted over lines) for E1: which list is hardest.
# "None" marks an empty list and is not a line of the page, so it is left out here.
# (An earlier version counted it, which gave recall 13.9 / 24.9 / 23.6 instead of 8.6 / 21.2 / 22.3.)
for s in SECTIONS:
    tp = npd = ng = 0
    for p in e1:
        a = [x for x in parse(p["pred"])[s] if x != "None"]
        b = [x for x in parse(p["gold"])[s] if x != "None"]
        ca, cb = Counter(re.sub(r"^\[\d+\]\s*", "", x) for x in a), Counter(re.sub(r"^\[\d+\]\s*", "", x) for x in b)
        tp += sum((ca & cb).values()); npd += sum(ca.values()); ng += sum(cb.values())
    pr, rc = tp / npd, tp / ng
    print(f"  E1 micro ID-free {s:14s} P {100*pr:5.1f} R {100*rc:5.1f} F1 {100*2*pr*rc/(pr+rc):5.1f}  gold items {ng}")
# test-set counts
t = read_preds(R, "e1_full", "test")
print("\ntest n", len(t), "fallback", sum(not p["located"] for p in t), "long", sum(p["long_answer"] for p in t), "no_change", sum(p["no_change"] for p in t))
