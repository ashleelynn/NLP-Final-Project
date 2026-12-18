"""Further exploratory analyses of the saved predictions (December 17, after a fourth review):
 (1) changing clicks split by which model predicts a change, with exact F1 and answer size;
 (2) how many answers of the untrained baselines are well formed;
 (3) number of optimizer updates of the data-amount runs.

Usage: python report_checks4.py <folder with metrics.py> <part 1 runs folder> <part 2 runs folder>"""
import json, re
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _load import read_preds
sys.path.insert(0, sys.argv[1])
from metrics import parse, SECTIONS, is_no_change
R1, R2 = sys.argv[2], sys.argv[3]
mean = lambda xs: 100 * sum(xs) / len(xs) if xs else float("nan")

for split in ("dev", "test"):
    e1 = {r["uid"]: r for r in read_preds(R1, "e1_full", split)}
    w = {r["uid"]: r for r in read_preds(R1, "e2_window25", split)}
    print(f"\n===== (1) CHANGING CLICKS BY WHICH MODEL PREDICTS A CHANGE, {split} =====")
    ch = [u for u in e1 if e1[u]["action_type"] == "click" and not e1[u]["no_change"]]
    groups = {"both predict a change": lambda u: not is_no_change(e1[u]["pred"]) and not is_no_change(w[u]["pred"]),
              "only full page predicts a change": lambda u: not is_no_change(e1[u]["pred"]) and is_no_change(w[u]["pred"]),
              "only window predicts a change": lambda u: is_no_change(e1[u]["pred"]) and not is_no_change(w[u]["pred"]),
              "both say no change": lambda u: is_no_change(e1[u]["pred"]) and is_no_change(w[u]["pred"])}
    for g, f in groups.items():
        sub = [u for u in ch if f(u)]
        print(f"  {g:34s} n={len(sub):3d} | exact F1 full {mean([e1[u]['exact_f1'] for u in sub]):5.1f} window {mean([w[u]['exact_f1'] for u in sub]):5.1f}"
              f" | ID-free full {mean([e1[u]['id_free_f1'] for u in sub]):5.1f} window {mean([w[u]['id_free_f1'] for u in sub]):5.1f}"
              f" | more than 20 changed lines: {sum(e1[u]['n_items'] > 20 for u in sub)} | long answers: {sum(e1[u]['long_answer'] for u in sub)}"
              f" | prompts identical: {sum(e1[u]['prompt'] == w[u]['prompt'] for u in sub)}")
    print(f"  all changing clicks                n={len(ch):3d} | exact F1 full {mean([e1[u]['exact_f1'] for u in ch]):5.1f} window {mean([w[u]['exact_f1'] for u in ch]):5.1f}"
          f" | more than 20 changed lines: {sum(e1[u]['n_items'] > 20 for u in ch)}")

    print(f"\n===== (2) WELL-FORMED ANSWERS OF THE UNTRAINED BASELINES, {split} =====")
    full_line = re.compile(r"^\[\d+\] \w+ '", re.M)
    for run in ("b_zeroshot", "b_twoshot", "e1_full"):
        rows = read_preds(R1, run, split)
        three = sum(all((s + ":") in r["pred"] for s in SECTIONS) for r in rows)
        line = sum(bool(full_line.search(r["pred"])) for r in rows)
        nc = sum(is_no_change(r["pred"]) for r in rows)
        ok = 0
        for r in rows:                      # every listed item is either None or a tree line
            d = parse(r["pred"]); items = [x for s in SECTIONS for x in d[s]]
            ok += bool(items) and all(x == "None" or re.match(r"^\[\d+\] \w+ '", x) for x in items)
        print(f"  {run:11s} n={len(rows)} | has all three list headers: {three} | contains a tree line ([id] role 'label'): {line}"
              f" | every item is None or a tree line: {ok} | answers 'no change': {nc} | exact F1 {mean([r['exact_f1'] for r in rows]):.1f}")

print("\n===== (3) TRAINING EXAMPLES AND OPTIMIZER UPDATES (two epochs, 8 examples per update) =====")
for folder, run in ((R2, "e4_frac25"), (R2, "e4_frac50"), (R1, "e1_full"), (R2, "x_moredata"), (R2, "h_holdout_reddit"), (R2, "h_holdout_map"), (R2, "x_rationale")):
    m = json.load(open(os.path.join(folder, run, "metrics.json")))
    t = m.get("training", {})
    print(f"  {run:18s} training examples {t.get('train_examples')} | updates {t.get('steps')} | long answers skipped {t.get('skipped_long_answers')} | pages cut {t.get('pages_cut_to_fit')}")
