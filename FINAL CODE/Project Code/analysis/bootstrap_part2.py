"""Bootstrap confidence intervals for the part 2 (generalisation) runs, resampling whole tasks.

Usage: python bootstrap_part2.py <folder with metrics.py> <part 1 runs folder> <part 2 runs folder> <output json>
Same procedure as bootstrap.py for part 1: 5,000 resamples of tasks with replacement, seed 0, middle 95%.
Differences are paired (same transitions scored by both models)."""
import json, random
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _load import read_preds, preds_path
sys.path.insert(0, sys.argv[1])
import metrics
R1, R2, OUT = sys.argv[2], sys.argv[3], sys.argv[4]
B = 5000


def load(folder, run, split):
    rows = {r["uid"]: r for r in read_preds(folder, run, split)}
    for r in rows.values():       # the files store scores rounded to 4 places; recompute them in full precision
        e, i = metrics.exact_prf(r["pred"], r["gold"])[2], metrics.id_free_prf(r["pred"], r["gold"])[2]
        assert abs(e - r["exact_f1"]) < 6e-5 and abs(i - r["id_free_f1"]) < 6e-5
        r["exact_f1"], r["id_free_f1"] = e, i
    return rows


def sampler(P, uids):
    """Resamples of the tasks that own these uids; returns a list of uid lists."""
    tasks = {}
    for u in uids:
        tasks.setdefault(P[u]["task_id"], []).append(u)
    tl = sorted(tasks)
    rng = random.Random(0)
    out = []
    for _ in range(B):
        pick = [tl[rng.randrange(len(tl))] for _ in tl]
        out.append([u for t in pick for u in tasks[t]])
    return out, len(tl)


def ci(fn, samples):
    vals = sorted(fn(s) for s in samples)
    return vals[int(0.025 * B)], vals[int(0.975 * B) - 1]


out = {}
def report(label, name, val, lo, hi, diff=False):
    star = " *" if diff and (lo > 0 or hi < 0) else ""
    fmt = "{:+6.1f} [{:+6.1f}, {:+6.1f}]" if diff else "{:6.1f} [{:6.1f}, {:6.1f}]"
    print(f"  {label:58s} " + fmt.format(val, lo, hi) + star)
    out[name] = [round(val, 3), round(lo, 3), round(hi, 3)]


E1 = {s: load(R1, "e1_full", s) for s in ("dev", "test")}
P2 = {r: load(R2, r, "dev") for r in ("h_holdout_reddit", "h_holdout_map", "e4_frac25", "e4_frac50", "x_moredata", "x_rationale", "x_authors")}
AUTH_TEST = load(R2, "x_authors", "test")
names = {"h_holdout_reddit": "reddit held out", "h_holdout_map": "map held out", "e4_frac25": "25% of data",
         "e4_frac50": "50% of data", "x_moredata": "extra data", "x_rationale": "rationale first", "x_authors": "authors' model"}
dev = sorted(E1["dev"])
for r, P in P2.items():
    assert sorted(P) == dev, r
    assert all(P[u]["gold"] == E1["dev"][u]["gold"] and P[u]["task_id"] == E1["dev"][u]["task_id"] for u in dev), r
assert sorted(AUTH_TEST) == sorted(E1["test"])
assert all(AUTH_TEST[u]["gold"] == E1["test"][u]["gold"] for u in AUTH_TEST)
print("checked: every part 2 file covers the same transitions, with the same reference answers, as part 1")

# the no-change baseline, scored per transition
base = {u: {"exact_f1": metrics.exact_prf(metrics.NO_CHANGE, E1["dev"][u]["gold"])[2],
            "id_free_f1": metrics.id_free_prf(metrics.NO_CHANGE, E1["dev"][u]["gold"])[2]} for u in dev}

S, nt = sampler(E1["dev"], dev)
print(f"\nDEV, all {len(dev)} transitions, {nt} tasks")
for key in ("exact_f1", "id_free_f1"):
    m = lambda s: 100 * sum(E1["dev"][u][key] for u in s) / len(s)
    report(f"{key}: E1 (full page, all data)", f"dev|{key}|e1_full", m(dev), *ci(m, S))
    for r, P in P2.items():
        m = lambda s, P=P: 100 * sum(P[u][key] for u in s) / len(s)
        report(f"{key}: {names[r]}", f"dev|{key}|{r}", m(dev), *ci(m, S))
        d = lambda s, P=P: 100 * sum(P[u][key] - E1["dev"][u][key] for u in s) / len(s)
        report(f"{key}: {names[r]} minus E1", f"dev|{key}|{r}|minus_e1", d(dev), *ci(d, S), diff=True)

print("\nDEV, pages of the held-out website only")
for site, run in (("reddit", "h_holdout_reddit"), ("map", "h_holdout_map")):
    sub = [u for u in dev if E1["dev"][u]["site"] == site]
    Ss, nts = sampler(E1["dev"], sub)
    P = P2[run]
    print(f" {site}: {len(sub)} transitions, {nts} tasks")
    for key in ("exact_f1", "id_free_f1"):
        for lab, src in (("E1 (trained on all sites)", E1["dev"]), ("site held out", P), ("no-change baseline", base)):
            m = lambda s, src=src: 100 * sum(src[u][key] for u in s) / len(s)
            report(f"{key}: {lab}", f"dev_{site}|{key}|{lab}", m(sub), *ci(m, Ss))
        d = lambda s: 100 * sum(P[u][key] - E1["dev"][u][key] for u in s) / len(s)
        report(f"{key}: held out minus E1", f"dev_{site}|{key}|heldout_minus_e1", d(sub), *ci(d, Ss), diff=True)
        d = lambda s: 100 * sum(P[u][key] - base[u][key] for u in s) / len(s)
        report(f"{key}: held out minus no-change", f"dev_{site}|{key}|heldout_minus_nochange", d(sub), *ci(d, Ss), diff=True)

test = sorted(E1["test"])
St, ntt = sampler(E1["test"], test)
print(f"\nTEST, all {len(test)} transitions, {ntt} tasks")
for key in ("exact_f1", "id_free_f1"):
    m = lambda s: 100 * sum(AUTH_TEST[u][key] for u in s) / len(s)
    report(f"{key}: authors' model", f"test|{key}|x_authors", m(test), *ci(m, St))
    d = lambda s: 100 * sum(AUTH_TEST[u][key] - E1["test"][u][key] for u in s) / len(s)
    report(f"{key}: authors' model minus E1", f"test|{key}|x_authors|minus_e1", d(test), *ci(d, St), diff=True)
json.dump(out, open(OUT, "w"), indent=1)
print("\n* = the interval of the difference excludes zero.  Saved:", OUT)
