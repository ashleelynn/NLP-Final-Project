"""Re-score the part 2 prediction files with metrics.py and compare with the saved metrics and the first run's printed scores.

Usage: python verify_part2.py <folder with metrics.py> <part 2 runs folder> <text output of the first part 2 run>"""
import json, re
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _load import read_preds, preds_path
sys.path.insert(0, sys.argv[1])          # folder with metrics.py
import metrics
R, OLD = sys.argv[2], sys.argv[3]
old = open(OLD).read()
old_scores = [json.loads(m) for m in re.findall(r'SCORES (\{.*?\})', old)]
print('SCORES lines in the first run output:', len(old_scores))
runs = [('h_holdout_reddit', ''), ('h_holdout_map', ''), ('e4_frac25', ''), ('e4_frac50', ''), ('x_moredata', ''),
        ('x_rationale', ''), ('x_authors', ''), ('x_authors', '_test')]
allok = True
for run, suf in runs:
    rows = read_preds(R, run, 'test' if suf else 'dev')
    m = json.load(open(f'{R}/{run}/metrics{suf}.json'))
    top = m['scores']
    n = len(rows)
    ex = [metrics.exact_prf(r['pred'], r['gold']) for r in rows]
    idf = [metrics.id_free_prf(r['pred'], r['gold']) for r in rows]
    mean = lambda xs: round(100 * sum(xs) / n, 2)
    mine = {'n': n, 'exact_precision': mean([e[0] for e in ex]), 'exact_recall': mean([e[1] for e in ex]),
            'exact_f1': mean([e[2] for e in ex]), 'id_free_precision': mean([e[0] for e in idf]),
            'id_free_recall': mean([e[1] for e in idf]), 'id_free_f1': mean([e[2] for e in idf])}
    # balanced accuracy
    ch = [r for r in rows if not metrics.is_no_change(r['gold'])]
    un = [r for r in rows if metrics.is_no_change(r['gold'])]
    rc = sum(not metrics.is_no_change(r['pred']) for r in ch) / len(ch)
    ru = sum(metrics.is_no_change(r['pred']) for r in un) / len(un)
    mine.update(balanced_acc=round(50 * (rc + ru), 2), recall_changing=round(100 * rc, 2), recall_unchanged=round(100 * ru, 2), n_unchanged=len(un))
    # per-row stored f1 matches recomputed
    row_ok = all(abs(r['exact_f1'] - e[2]) < 6e-5 and abs(r['id_free_f1'] - i[2]) < 6e-5 for r, e, i in zip(rows, ex, idf))
    saved_ok = all(abs(top[k] - v) < 0.011 for k, v in mine.items() if k in top)
    match_old = [o for o in old_scores if o['n'] == n and all(abs(o[k] - v) < 0.011 for k, v in mine.items() if k in o)]
    print(f"{run+suf:22s} n={n} F1={mine['exact_f1']} IDfree={mine['id_free_f1']} BalAcc={mine['balanced_acc']} "
          f"rec_unch={mine['recall_unchanged']} | rows ok: {row_ok} | saved metrics ok: {saved_ok} | same as first run: {bool(match_old)}")
    allok &= row_ok and saved_ok and bool(match_old)
print('ALL OK' if allok else 'SOMETHING DIFFERS')
