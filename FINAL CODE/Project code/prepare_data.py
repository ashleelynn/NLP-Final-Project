"""Download the released data, clean it, and split it by task.

Output: data/train.jsonl, data/dev.jsonl, data/test.jsonl, data/stats.json
        data/train_extra.jsonl  (only with --extra: more training rows from the larger original release)
Run:    python prepare_data.py            (add --extra for the extra training rows)
"""
import argparse, json, os, random, re
import pandas as pd
from metrics import parse, SECTIONS, is_no_change
from wm_common import acted_line, site_of

REPO = "thuml/webarena-world-model-cot"
EXTRA_REPO = "LangAGI-Lab/world_model_for_wa_desc_with_tao_dataset_with_transition_count"
EXTRA_FILE = "data/train-00000-of-00001.parquet"
PAT = re.compile(
    r"URL: (.*?)\n OBJECTIVE: (.*?)\n PREVIOUS ACTION: (.*?)\n CURRENT OBSERVATION: (.*)\n CURRENT ACTION: (.*?)"
    r"Please give the result directly", re.S)
ERROR_PREFIXES = ("Attempt to perfom", "The previous prediction")  # environment messages, not actions


def mirror(name):
    """Path of a file copied from Cloud Storage (used when the session has no internet), or None."""
    base = os.environ.get("WEBWM_HF")
    p = os.path.join(base, "data", name) if base else None
    return p if p and os.path.exists(p) else None


def load(local_dir=None):
    if not local_dir and mirror("train.parquet"):
        local_dir = os.path.dirname(mirror("train.parquet"))
    if local_dir:
        paths = [os.path.join(local_dir, f) for f in ("train.parquet", "test.parquet")]
    else:
        from huggingface_hub import hf_hub_download
        paths = [hf_hub_download(REPO, f, repo_type="dataset") for f in ("train.parquet", "test.parquet")]
    return pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)


def lists_to_target(d):
    return "\n\n".join(s + ":\n" + "\n".join(d[s] or ["None"]) for s in SECTIONS)


def clean_target(answer):
    """Keep only the item lists (drop the GPT-4o-mini rationale before </think>)."""
    return lists_to_target(parse(answer))


def make_row(uid, task_id, step_idx, url, objective, prev, page, action, target, rationale=""):
    return {
        "uid": uid, "task_id": int(task_id), "step_idx": int(step_idx),
        "url": url, "site": site_of(url), "objective": objective, "prev_action": prev,
        "page": page, "action": action, "action_type": action.split(" ")[0].split("\n")[0],
        "located": acted_line(page.split("\n"), action) is not None,  # can we find the acted-on element?
        "target": target, "no_change": is_no_change(target),
        "n_items": sum(len([x for x in parse(target)[s] if x != "None"]) for s in SECTIONS),
        "rationale": rationale,
    }


def build_extra(train_tasks, used_keys, extra_local=None):
    """Training rows from the 14,744-row original release that are not in the 6,410-row release."""
    extra_local = extra_local or mirror("extra.parquet")
    if extra_local:
        path = extra_local
    else:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(EXTRA_REPO, EXTRA_FILE, repo_type="dataset")
    df = pd.read_parquet(path)
    col = lambda v: [l.strip() for l in str(v).split("\n") if l.strip() and l.strip() not in ("None", "nan")]
    rows, seen = [], set(used_keys)
    for i, r in df.iterrows():
        if int(r["task_id"]) not in train_tasks:
            continue
        page, action = str(r["observation"]).strip(), str(r["current_action"]).strip()
        if action.startswith(ERROR_PREFIXES) or (page, action) in seen:
            continue
        seen.add((page, action))
        d = {"New items": col(r["new_items"]), "Deleted items": col(r["deleted_items"]),
             "Updated items": col(r["updated_items"])}
        prev = list(r["previous_actions"])[-1] if len(r["previous_actions"]) else "None"
        rows.append(make_row(f"x{i}", r["task_id"], r["step_idx"], str(r["url"]).strip(),
                             str(r["objective"]).strip(), str(prev).strip(), page, action, lists_to_target(d)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local_dir", default=None, help="folder with train.parquet and test.parquet (skips download)")
    ap.add_argument("--extra", action="store_true", help="also build data/train_extra.jsonl")
    ap.add_argument("--extra_local", default=None, help="local parquet of the larger release (skips download)")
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
        rationale = r["answer"].split("</think>")[0].strip() if "</think>" in r["answer"] else ""
        rows.append(make_row(i, r["task_id"], r["step_idx"], url, objective, prev, page, action,
                             clean_target(r["answer"]), rationale))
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
        sites = {}
        for r in part:
            sites[r["site"]] = sites.get(r["site"], 0) + 1
        stats[name] = {
            "rows": len(part), "tasks": len({r["task_id"] for r in part}),
            "no_change_pct": round(100 * sum(r["no_change"] for r in part) / len(part), 1),
            "located_pct": round(100 * sum(r["located"] for r in part) / len(part), 1),
            "median_items": sorted(r["n_items"] for r in part)[len(part) // 2],
            "sites": dict(sorted(sites.items())),
        }

    if a.extra or a.extra_local:
        train_tasks = {t for t, s in split_of.items() if s == "train"}
        extra = build_extra(train_tasks, seen, a.extra_local)
        with open(os.path.join(a.out, "train_extra.jsonl"), "w") as f:
            for r in extra:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats["train_extra"] = {"rows": len(extra), "tasks": len({r["task_id"] for r in extra}),
                                "no_change_pct": round(100 * sum(r["no_change"] for r in extra) / max(len(extra), 1), 1)}
    json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
