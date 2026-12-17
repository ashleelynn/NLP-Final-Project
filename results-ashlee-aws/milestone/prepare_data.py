"""Download the released data, clean it, and split it by task.

Output: data/train.jsonl, data/dev.jsonl, data/test.jsonl, data/stats.json
Run:    python prepare_data.py
"""
import argparse, json, os, random, re
import pandas as pd
from metrics import parse, SECTIONS, is_no_change
from wm_common import acted_line

REPO = "thuml/webarena-world-model-cot"
PAT = re.compile(
    r"URL: (.*?)\n OBJECTIVE: (.*?)\n PREVIOUS ACTION: (.*?)\n CURRENT OBSERVATION: (.*)\n CURRENT ACTION: (.*?)"
    r"Please give the result directly", re.S)
ERROR_PREFIXES = ("Attempt to perfom", "The previous prediction")  # environment messages, not actions


def load(local_dir=None):
    if local_dir:
        paths = [os.path.join(local_dir, f) for f in ("train.parquet", "test.parquet")]
    else:
        from huggingface_hub import hf_hub_download
        paths = [hf_hub_download(REPO, f, repo_type="dataset") for f in ("train.parquet", "test.parquet")]
    return pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)


def clean_target(answer):
    """Keep only the item lists (drop the GPT-4o-mini rationale before </think>)."""
    d = parse(answer.split("</think>")[-1])
    return "\n\n".join(s + ":\n" + "\n".join(d[s] or ["None"]) for s in SECTIONS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local_dir", default=None, help="folder with train.parquet and test.parquet (skips download)")
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    df = load(a.local_dir)
    stats = {"rows_released": len(df)}
    rows, bad = [], 0
    for i, r in df.iterrows():
        tail = r["question"][r["question"].rfind("Here's the task for you:"):]
        m = PAT.search(tail)
        if not m:
            bad += 1
            continue
        url, objective, prev, page, action = (x.strip() for x in m.groups())
        target = clean_target(r["answer"])
        rows.append({
            "uid": i, "task_id": int(r["task_id"]), "step_idx": int(r["step_idx"]),
            "url": url, "objective": objective, "prev_action": prev,
            "page": page, "action": action, "action_type": action.split(" ")[0].split("\n")[0],
            "located": acted_line(page.split("\n"), action) is not None,  # can we find the acted-on element?
            "target": target, "no_change": is_no_change(target),
            "n_items": sum(len([x for x in parse(target)[s] if x != "None"]) for s in SECTIONS),
        })
    stats["unparsed"] = bad

    n = len(rows)
    rows = [r for r in rows if not r["action"].startswith(ERROR_PREFIXES)]
    stats["dropped_error_messages"] = n - len(rows)
    n = len(rows)
    seen, keep = set(), []
    for r in rows:
        key = (r["page"], r["action"])
        if key not in seen:
            seen.add(key)
            keep.append(r)
    rows = keep
    stats["dropped_duplicates"] = n - len(rows)
    stats["rows_clean"] = len(rows)

    tasks = sorted({r["task_id"] for r in rows})
    random.Random(a.seed).shuffle(tasks)
    cut1, cut2 = int(0.8 * len(tasks)), int(0.9 * len(tasks))
    split_of = {t: "train" for t in tasks[:cut1]}
    split_of.update({t: "dev" for t in tasks[cut1:cut2]})
    split_of.update({t: "test" for t in tasks[cut2:]})

    os.makedirs(a.out, exist_ok=True)
    stats["tasks"] = len(tasks)
    for name in ("train", "dev", "test"):
        part = [r for r in rows if split_of[r["task_id"]] == name]
        with open(os.path.join(a.out, name + ".jsonl"), "w") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[name] = {
            "rows": len(part), "tasks": len({r["task_id"] for r in part}),
            "no_change_pct": round(100 * sum(r["no_change"] for r in part) / len(part), 1),
            "located_pct": round(100 * sum(r["located"] for r in part) / len(part), 1),
            "median_items": sorted(r["n_items"] for r in part)[len(part) // 2],
        }
    json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
