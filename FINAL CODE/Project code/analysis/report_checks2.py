"""More checks of statements in the report: balanced accuracy on located and fallback actions,
the 93 cut dev pages scored under every run, and the 1.5B models against the authors' model
(paired task-level bootstrap).

Usage: python report_checks2.py <folder with metrics.py> <part 1 runs folder> <part 2 runs folder>"""
import sys, json, re, random
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _load import read_preds, preds_path
sys.path.insert(0, sys.argv[1])
from metrics import exact_prf, id_free_prf, is_no_change
R1, R2 = sys.argv[2], sys.argv[3]
def load(p): return [json.loads(l) for l in open(p)]
def f1(p): return exact_prf(p["pred"], p["gold"])[2]
def idf(p): return id_free_prf(p["pred"], p["gold"])[2]
def bal(rows):
    ch = [p for p in rows if not p["no_change"]]; nc = [p for p in rows if p["no_change"]]
    a = sum(not is_no_change(p["pred"]) for p in ch) / len(ch); b = sum(is_no_change(p["pred"]) for p in nc) / len(nc)
    return 100 * (a + b) / 2, 100 * a, 100 * b
print("balanced accuracy (recall changed / recall unchanged), dev")
for r in ["e2_window5", "e2_window25", "e1_full", "e3_big_window25"]:
    rows = read_preds(R1, r, "dev")
    for name, sub in [("all", rows), ("located", [p for p in rows if p["located"]]), ("fallback", [p for p in rows if not p["located"]])]:
        b = bal(sub); print(f"  {r:16s} {name:8s} bal {b[0]:5.1f}  changed {b[1]:5.1f}  unchanged {b[2]:5.1f}")
e1 = read_preds(R1, "e1_full", "dev")
cutu = {p["uid"] for p in e1 if p["page_cut"]}
print("\nthe 93 dev transitions whose page E1 saw cut, scored under each run (exact / ID-free)")
for r in ["e2_none", "e2_window5", "e2_window25", "e1_full", "e3_big_window25", "e3_big_full"]:
    rows = read_preds(R1, r, "dev")
    a = [p for p in rows if p["uid"] in cutu]; b = [p for p in rows if p["uid"] not in cutu and not p["long_answer"]]
    print(f"  {r:16s} cut pages {100*sum(map(f1,a))/len(a):5.1f}/{100*sum(map(idf,a))/len(a):5.1f} | uncut, short answers {100*sum(map(f1,b))/len(b):5.1f}/{100*sum(map(idf,b))/len(b):5.1f}")
print("  located among cut:", sum(p["located"] for p in e1 if p["uid"] in cutu))
la = [p for p in e1 if p["uid"] in cutu and p["located"]]; lb = [p for p in read_preds(R1, "e2_window25", "dev") if p["uid"] in cutu and p["located"]]
print(f"  located cut pages: E1 {100*sum(map(f1,la))/len(la):.1f}/{100*sum(map(idf,la))/len(la):.1f}  window25 {100*sum(map(f1,lb))/len(lb):.1f}/{100*sum(map(idf,lb))/len(lb):.1f}  n={len(la)}")

# 1.5B full vs authors on test, task-level paired bootstrap (same recipe as the paper)
def boot(a, b, n=5000):
    tasks = sorted({p["task_id"] for p in a}); A = {}; B = {}
    for p in a: A.setdefault(p["task_id"], []).append(f1(p))
    for p in b: B.setdefault(p["task_id"], []).append(f1(p))
    rng = random.Random(0); d = []
    for _ in range(n):
        s = [rng.choice(tasks) for _ in tasks]
        xa = [v for t in s for v in A[t]]; xb = [v for t in s for v in B[t]]
        d.append(100 * (sum(xa) / len(xa) - sum(xb) / len(xb)))
    d.sort(); return d[int(.025 * n)], d[int(.975 * n) - 1]
au_t = read_preds(R2, "x_authors", "test"); au_d = read_preds(R2, "x_authors", "dev")
for r in ["e3_big_full", "e3_big_window25"]:
    t = read_preds(R1, r, "test"); d = read_preds(R1, r, "dev")
    kt = {p["uid"]: p for p in au_t}; kd = {p["uid"]: p for p in au_d}
    assert [p["uid"] for p in t] == [p["uid"] for p in au_t] or set(kt) == {p["uid"] for p in t}
    at = [kt[p["uid"]] for p in t]; ad = [kd[p["uid"]] for p in d]
    mt = 100 * (sum(map(f1, t)) - sum(map(f1, at))) / len(t); md = 100 * (sum(map(f1, d)) - sum(map(f1, ad))) / len(d)
    print(f"\n{r} minus authors: test {mt:+.1f} {tuple(round(x,1) for x in boot(t, at))} | dev {md:+.1f} {tuple(round(x,1) for x in boot(d, ad))}")
