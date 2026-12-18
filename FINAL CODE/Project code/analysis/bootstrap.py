"""Bootstrap confidence intervals, resampling whole tasks (examples from one task are related)."""
import sys, json, random
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _load import read_preds
R = sys.argv[1]
B = 5000
def load(run, split):
    suf = "" if split == "dev" else "_test"
    return {r["uid"]: r for r in read_preds(R, run, "test" if suf else "dev")}
runs = ["e1_full", "e2_window25", "e2_window5", "e2_none", "e3_big_window25", "e3_big_full", "b_twoshot"]
out = {}
for split in ("dev", "test"):
    P = {r: load(r, split) for r in runs}
    uids = sorted(P["e1_full"])
    assert all(sorted(P[r]) == uids for r in runs)
    tasks = {}
    for u in uids:
        tasks.setdefault(P["e1_full"][u]["task_id"], []).append(u)
    tl = sorted(tasks)
    rng = random.Random(0)
    samples = []
    for _ in range(B):
        pick = [tl[rng.randrange(len(tl))] for _ in tl]
        samples.append([u for t in pick for u in tasks[t]])
    def stat(fn):
        vals = sorted(fn(s) for s in samples)
        return vals[int(0.025 * B)], vals[int(0.975 * B) - 1]
    print(f"\n{split}: {len(uids)} examples, {len(tl)} tasks")
    for key in ("exact_f1", "id_free_f1"):
        for r in runs:
            mean = lambda s, r=r: 100 * sum(P[r][u][key] for u in s) / len(s)
            lo, hi = stat(mean)
            line = f"  {key:11s} {r:16s} {mean(uids):5.1f}  95% CI [{lo:5.1f}, {hi:5.1f}]"
            if r != "e1_full":
                d = lambda s, r=r: 100 * sum(P[r][u][key] - P["e1_full"][u][key] for u in s) / len(s)
                dlo, dhi = stat(d)
                line += f"   vs E1: {d(uids):+5.1f} [{dlo:+5.1f}, {dhi:+5.1f}] {'*' if dlo > 0 or dhi < 0 else ''}"
                out[(split, key, r)] = (d(uids), dlo, dhi)
            else:
                out[(split, key, r)] = (mean(uids), lo, hi)
            print(line)
    # 1.5B window vs 0.5B window (same context)
    for key in ("exact_f1", "id_free_f1"):
        d = lambda s: 100 * sum(P["e3_big_window25"][u][key] - P["e2_window25"][u][key] for u in s) / len(s)
        dlo, dhi = stat(d)
        print(f"  {key:11s} 1.5B w25 vs 0.5B w25: {d(uids):+5.1f} [{dlo:+5.1f}, {dhi:+5.1f}]")
json.dump({"|".join(k): v for k, v in out.items()}, open("boot.json", "w"), indent=1)
