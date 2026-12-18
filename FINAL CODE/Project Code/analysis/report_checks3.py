"""Exploratory analyses of the saved predictions, added on December 17 after a third review:
 (1) clicks: how often each model wrongly says "no change" when a click changes the page;
 (2) seen / unseen answers, with unchanged transitions and long answers taken out;
 (3) how much of the exact F1 comes from correctly written "None" entries of empty lists;
 (4) precision and recall over changed lines, E1 against the authors' model;
 (5) how many dev prompts are identical for the full page and the 25-line window.

Usage: python report_checks3.py <folder with metrics.py> <part 1 runs folder> <part 2 runs folder>"""
import json, random, re
from collections import Counter
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _load import read_preds
sys.path.insert(0, sys.argv[1])
from metrics import parse, SECTIONS, is_no_change
R1, R2 = sys.argv[2], sys.argv[3]
B = 5000
ID = re.compile(r"^\[\d+\]\s*")
mean = lambda xs: 100 * sum(xs) / max(1, len(xs))


def boot(rows_by_uid, uids, fn):
    """95% interval of fn(list of uids), resampling whole tasks (same procedure as bootstrap.py)."""
    tasks = {}
    for u in uids:
        tasks.setdefault(rows_by_uid[u]["task_id"], []).append(u)
    tl = sorted(tasks); rng = random.Random(0); vals = []
    for _ in range(B):
        s = [u for t in (tl[rng.randrange(len(tl))] for _ in tl) for u in tasks[t]]
        vals.append(fn(s))
    vals.sort()
    return vals[int(0.025 * B)], vals[int(0.975 * B) - 1]


def lines(text, id_free):
    """Changed lines of an answer per list, without the "None" entries of empty lists."""
    d = parse(text)
    return {s: Counter((ID.sub("", x) if id_free else x) for x in d[s] if x != "None") for s in SECTIONS}


def line_counts(pred, gold, id_free=True):
    P, G = lines(pred, id_free), lines(gold, id_free)
    if not id_free:                      # the exact metric matches sets, not multisets
        P = {s: Counter(set(P[s])) for s in SECTIONS}; G = {s: Counter(set(G[s])) for s in SECTIONS}
    tp = sum(sum((P[s] & G[s]).values()) for s in SECTIONS)
    return tp, sum(sum(P[s].values()) for s in SECTIONS), sum(sum(G[s].values()) for s in SECTIONS)


def f1(tp, n_p, n_g):
    p = tp / n_p if n_p else 0.0; r = tp / n_g if n_g else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


for split in ("dev", "test"):
    e1 = {r["uid"]: r for r in read_preds(R1, "e1_full", split)}
    w25 = {r["uid"]: r for r in read_preds(R1, "e2_window25", split)}
    print(f"\n===== (1) CLICKS, {split} =====")
    cl = [u for u in e1 if e1[u]["action_type"] == "click"]
    ch = [u for u in cl if not e1[u]["no_change"]]
    print(f"clicks: {len(cl)}, of which the page changes: {len(ch)}")
    for name, P in (("E1 full page", e1), ("25-line window", w25)):
        miss = sum(is_no_change(P[u]["pred"]) for u in ch)
        print(f"  {name:16s} click exact F1 {mean([P[u]['exact_f1'] for u in cl]):5.1f} | on changing clicks {mean([P[u]['exact_f1'] for u in ch]):5.1f}"
              f" | says 'no change' on {miss} of {len(ch)} changing clicks ({100 * miss / len(ch):.1f}%)")
    d = lambda s: 100 * sum(is_no_change(w25[u]["pred"]) - is_no_change(e1[u]["pred"]) for u in s) / len(s)
    lo, hi = boot(e1, ch, d)
    print(f"  missed-change rate, window minus full page: {d(ch):+.1f} points [{lo:+.1f}, {hi:+.1f}]")
    allch = [u for u in e1 if not e1[u]["no_change"]]
    for typ, n in Counter(e1[u]["action_type"] for u in allch).most_common():
        sub = [u for u in allch if e1[u]["action_type"] == typ]
        print(f"    {typ:10s} changing {n:3d} | missed: full page {sum(is_no_change(e1[u]['pred']) for u in sub):3d}, window {sum(is_no_change(w25[u]['pred']) for u in sub):3d}"
              f" | located {sum(e1[u]['located'] for u in sub)}")
    loc = [u for u in ch if e1[u]["located"]]
    print(f"  changing clicks that are located: {len(loc)}; missed there: full page {sum(is_no_change(e1[u]['pred']) for u in loc)}, window {sum(is_no_change(w25[u]['pred']) for u in loc)}")

    if split == "dev":
        print("\n===== (5) IDENTICAL PROMPTS, dev =====")
        same = [u for u in e1 if e1[u]["prompt"] == w25[u]["prompt"]]
        diff = [u for u in e1 if u not in set(same)]
        print(f"prompts identical for full page and 25-line window: {len(same)} of {len(e1)}")
        for lab, sub in (("identical prompts", same), ("different prompts", diff)):
            print(f"  {lab}: n={len(sub)} | exact F1 full {mean([e1[u]['exact_f1'] for u in sub]):.1f} window {mean([w25[u]['exact_f1'] for u in sub]):.1f}"
                  f" | ID-free full {mean([e1[u]['id_free_f1'] for u in sub]):.1f} window {mean([w25[u]['id_free_f1'] for u in sub]):.1f}"
                  f" | changing {sum(not e1[u]['no_change'] for u in sub)}, missed: full {sum(is_no_change(e1[u]['pred']) and not e1[u]['no_change'] for u in sub)}"
                  f" window {sum(is_no_change(w25[u]['pred']) and not e1[u]['no_change'] for u in sub)}")

    print(f"\n===== (2) SEEN / UNSEEN ANSWERS, {split} (exact F1 / ID-free F1) =====")
    runs = {"E1": e1, "1.5B full": {r["uid"]: r for r in read_preds(R1, "e3_big_full", split)}}
    try:
        runs["authors"] = {r["uid"]: r for r in read_preds(R2, "x_authors", split)}
    except FileNotFoundError:
        pass
    groups = {"all": lambda r: True, "changing only": lambda r: not r["no_change"],
              "changing, short answers": lambda r: not r["no_change"] and not r["long_answer"]}
    print("unchanged transitions that are 'seen':", sum(r["no_change"] and r["answer_seen"] for r in e1.values()), "of", sum(r["no_change"] for r in e1.values()))
    for g, keep in groups.items():
        for name, P in runs.items():
            se = [u for u in e1 if keep(e1[u]) and e1[u]["answer_seen"]]; un = [u for u in e1 if keep(e1[u]) and not e1[u]["answer_seen"]]
            a, b = mean([P[u]["exact_f1"] for u in se]), mean([P[u]["exact_f1"] for u in un])
            line = (f"  {g:24s} {name:10s} seen n={len(se):3d} {a:5.1f} / {mean([P[u]['id_free_f1'] for u in se]):5.1f}"
                    f" | unseen n={len(un):3d} {b:5.1f} / {mean([P[u]['id_free_f1'] for u in un]):5.1f} | gap {a - b:5.1f}")
            if name == "E1":
                ids = se + un; S = set(se)
                def gap(s, P=P, S=S):
                    x = [P[u]["exact_f1"] for u in s if u in S]; y = [P[u]["exact_f1"] for u in s if u not in S]
                    return mean(x) - mean(y)
                lo, hi = boot(e1, ids, gap)
                line += f" [{lo:.1f}, {hi:.1f}]"
            print(line)

    print(f"\n===== (3) CREDIT FOR 'None' ENTRIES, {split}, changing transitions =====")
    chg = [u for u in e1 if not e1[u]["no_change"]]
    for name, P in runs.items():
        pos0 = pos0_idf = 0; f_std = []; f_non = []; f_non_idf = []
        for u in chg:
            tp, n_p, n_g = line_counts(P[u]["pred"], P[u]["gold"], id_free=False)
            tpi, n_pi, n_gi = line_counts(P[u]["pred"], P[u]["gold"], id_free=True)
            pos0 += P[u]["exact_f1"] > 0 and tp == 0
            pos0_idf += P[u]["exact_f1"] > 0 and tpi == 0
            f_std.append(P[u]["exact_f1"]); f_non.append(f1(tp, n_p, n_g)); f_non_idf.append(f1(tpi, n_pi, n_gi))
        print(f"  {name:10s} n={len(chg)} | exact F1 {mean(f_std):.1f} | exact F1 without 'None' entries {mean(f_non):.1f} | ID-free F1 {mean([P[u]['id_free_f1'] for u in chg]):.1f}"
              f" | ID-free without 'None' {mean(f_non_idf):.1f} | positive exact F1 but no changed line matched: {pos0} (ID-free: {pos0_idf})")

    print(f"\n===== (4) PRECISION AND RECALL OVER CHANGED LINES, {split} (IDs ignored, 'None' entries left out) =====")
    for name, P in runs.items():
        tp = n_p = n_g = 0
        for u in P:
            a, b, c = line_counts(P[u]["pred"], P[u]["gold"], id_free=True)
            tp += a; n_p += b; n_g += c
        print(f"  {name:10s} predicted {n_p:6d} | reference {n_g:6d} | matched {tp:5d} | precision {100 * tp / n_p:.1f} | recall {100 * tp / n_g:.1f}"
              f" | mean lines written on changing transitions {n_p / len(chg):.1f}")
