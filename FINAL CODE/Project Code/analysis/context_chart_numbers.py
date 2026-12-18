"""Numbers behind the page-context figure of the report (Section 6.1), from the saved predictions.

For each version of the 0.5B model, on dev and on test:
  exact F1 on located and on fallback actions (with the no-change baseline for each group),
  how many fallback actions it answers with "no change",
  how many of the clicks that change the page it wrongly answers with "no change",
  how many unchanged transitions it answers with a change.

Usage: python context_chart_numbers.py <repository root>"""
import os, sys
R = sys.argv[1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, 'code'))
from _load import read_preds
from metrics import exact_prf, is_no_change, NO_CHANGE
R1 = os.path.join(R, 'results', 'part1')
RUNS = [('no page', 'e2_none'), ('5-line window', 'e2_window5'), ('25-line window', 'e2_window25'), ('full page (E1)', 'e1_full')]
mean = lambda xs: 100 * sum(xs) / max(1, len(xs))

for split in ('dev', 'test'):
    base = read_preds(R1, 'e1_full', split)
    loc = [r for r in base if r['located']]; fb = [r for r in base if not r['located']]
    nc_f1 = lambda rows: mean([exact_prf(NO_CHANGE, r['gold'])[2] for r in rows])
    print(f"===== {split}: {len(loc)} located actions, {len(fb)} fallback actions =====")
    print(f"{'always no change':16s} exact F1 located {nc_f1(loc):5.1f} | fallback {nc_f1(fb):5.1f}")
    for name, run in RUNS:
        rows = read_preds(R1, run, split)
        L = [r for r in rows if r['located']]; F = [r for r in rows if not r['located']]
        changing = [r for r in rows if not r['no_change']]; unchanged = [r for r in rows if r['no_change']]
        clicks = [r for r in changing if r['action_type'] == 'click']
        missed = sum(1 for r in clicks if is_no_change(r['pred']))
        print(f"{name:16s} exact F1 located {mean([r['exact_f1'] for r in L]):5.1f} | fallback {mean([r['exact_f1'] for r in F]):5.1f} | "
              f"fallback answered 'no change': {sum(1 for r in F if is_no_change(r['pred']))} of {len(F)} | "
              f"changing clicks answered 'no change': {missed} of {len(clicks)} ({100 * missed / len(clicks):.1f}%) | "
              f"unchanged answered with a change: {sum(1 for r in unchanged if not is_no_change(r['pred']))} of {len(unchanged)}")
    print("(Per-example scores are stored to 4 decimals, so a mean can differ by 0.1 from the summary files.)")
