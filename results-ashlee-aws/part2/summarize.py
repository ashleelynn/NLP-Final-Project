"""Collects every finished run into tables, and saves examples for the paper and errors to label.

Run: python summarize.py
Writes into runs/: summary.txt, summary.json, examples_for_paper.json, errors_to_label.txt
"""
import glob, json, os, random

from metrics import NO_CHANGE, breakdowns, id_free_key, score_all

ORDER = ["no_change", "b_zeroshot", "b_twoshot", "e1_full", "e2_window25", "e2_window5", "e2_none",
         "e3_big_window25", "e3_big_window5", "e3_big_full", "h_holdout_reddit", "h_holdout_map",
         "e4_frac25", "e4_frac50", "x_moredata", "x_rationale", "x_authors"]
LABEL = {"no_change": "Always 'no change'", "b_zeroshot": "0.5B zero-shot", "b_twoshot": "0.5B two-shot",
         "e1_full": "0.5B LoRA, full page (E1)", "e2_window25": "0.5B LoRA, 25-line window",
         "e2_window5": "0.5B LoRA, 5-line window", "e2_none": "0.5B LoRA, no page",
         "e3_big_window25": "1.5B LoRA, 25-line window", "e3_big_window5": "1.5B LoRA, 5-line window",
         "e3_big_full": "1.5B LoRA, full page", "h_holdout_reddit": "0.5B LoRA, reddit held out",
         "h_holdout_map": "0.5B LoRA, map held out", "e4_frac25": "0.5B LoRA, 25% of data",
         "e4_frac50": "0.5B LoRA, 50% of data", "x_moredata": "0.5B LoRA, extra data",
         "x_rationale": "0.5B LoRA, rationale first", "x_authors": "RLVR-World authors' model (saw these tasks)"}
OUT = []


def say(s=""):
    print(s)
    OUT.append(s)


def v(x):
    return "   -  " if x is None else f"{x:6.1f}"


def table(title, header, rows):
    say("\n" + title)
    say("  " + header)
    for r in rows:
        say("  " + r)


def load(split):
    suffix = "" if split == "dev" else "_" + split
    runs = {}
    for f in glob.glob(f"runs/*/metrics{suffix}.json"):
        runs[os.path.basename(os.path.dirname(f))] = json.load(open(f))
    # the 'no change' baseline needs no model; score it here with the same breakdowns
    rows = None
    for f in sorted(glob.glob(f"runs/*/preds{suffix}.jsonl")):
        if "x_authors" in f:
            continue
        rows = [json.loads(l) for l in open(f)]
        break
    if rows and os.path.exists("data/train.jsonl"):
        seen = {id_free_key(json.loads(l)["target"]) for l in open("data/train.jsonl")}
        for r in rows:
            r["target"] = r["gold"]
            r["answer_seen"] = id_free_key(r["gold"]) in seen     # relative to the full training set
        preds = [NO_CHANGE] * len(rows)
        runs["no_change"] = {"scores": score_all(preds, [r["target"] for r in rows]),
                             "breakdowns": breakdowns(rows, preds)}
    return runs


def main():
    dev = load("dev")
    names = [n for n in ORDER if n in dev] + sorted(n for n in dev if n not in ORDER)
    say("RESULTS SUMMARY  (all numbers are percentages; dev = held-out development tasks)")

    rows = []
    for n in names:
        m, s = dev[n], dev[n]["scores"]
        rows.append(f"{LABEL.get(n, n):44s} {s['n']:4d} {v(s['exact_precision'])} {v(s['exact_recall'])} "
                    f"{v(s['exact_f1'])} {v(s['id_free_f1'])} {v(s.get('balanced_acc'))} "
                    f"{v(m.get('eval', {}).get('hit_token_cap_pct'))} {v(m.get('eval', {}).get('pages_cut_pct'))}")
    table("1. MAIN TABLE (dev)", f"{'run':44s}    n      P      R     F1  IDfree BalAcc  %capped %pagecut", rows)

    def by(group, keys, title):
        rows = []
        for n in names:
            b = dev[n].get("breakdowns", {}).get(group, {})
            cells = []
            for k in keys:
                s = b.get(k)
                cells.append(f"{v(s['exact_f1'])} {v(s['id_free_f1'])} {s['n']:4d}" if s and s.get("n") else "   -      -     0")
            rows.append(f"{LABEL.get(n, n):44s} " + " | ".join(cells))
        table(title, f"{'run':44s} " + " | ".join(f"{k:>8s}: F1 IDfree  n" for k in keys), rows)

    by("target", ["located", "fallback"], "2. BY TARGET (can the acted-on element be found on the page?)")
    by("answer_length", ["short", "long"], "3. BY ANSWER LENGTH (long = over 768 tokens, never seen in training)")
    by("answer_seen_in_training", ["seen", "unseen"], "4. WAS THE SAME ANSWER IN THE TRAINING DATA? (ids and order ignored)")
    by("site", ["shopping", "shopping_admin", "gitlab", "reddit", "map"], "5. BY WEBSITE (for held-out runs, that site was never trained on)")
    by("action_type", ["click", "type", "scroll", "hover", "goto", "go_back"], "6. BY ACTION TYPE")
    by("n_items", ["0", "1-5", "6-20", "21+"], "7. BY NUMBER OF CHANGED ITEMS")

    rows = []
    for n in names:
        s = dev[n].get("scores_extended_budget")
        if s:
            b = dev[n]["breakdowns_extended_budget"]["answer_length"]
            rows.append(f"{LABEL.get(n, n):44s} all: F1 {v(s['exact_f1'])} IDfree {v(s['id_free_f1'])} | "
                        f"long answers: F1 {v(b.get('long', {}).get('exact_f1'))} IDfree {v(b.get('long', {}).get('id_free_f1'))}")
    if rows:
        table("8. WITH THE EXTENDED DECODING BUDGET (answers that hit the cap re-decoded with a 4,096-token cap)", "", rows)

    rows = []
    for n in names:
        t = dev[n].get("training")
        if t:
            rows.append(f"{LABEL.get(n, n):44s} {t['train_examples']:5d} {t['skipped_long_answers']:5d} "
                        f"{t['pages_cut_to_fit']:5d} {t['skipped_out_of_memory']:4d} {t['train_minutes']:7.1f} "
                        f"{t['tokens_per_second']:6d} {dev[n].get('eval', {}).get('minutes', 0):6.1f}  {dev[n].get('gpu')}")
    table("9. TRAINING DETAILS", f"{'run':44s} train skipLong pagecut oom trainMin  tok/s evalMin  GPU", rows)

    test = load("test")
    if len(test) > 1:
        rows = []
        for n in [x for x in ORDER if x in test] + sorted(x for x in test if x not in ORDER):
            s = test[n]["scores"]
            b = test[n].get("breakdowns", {})
            sh, lo = b.get("answer_length", {}).get("short", {}), b.get("target", {}).get("located", {})
            rows.append(f"{LABEL.get(n, n):44s} {s['n']:4d} {v(s['exact_precision'])} {v(s['exact_recall'])} "
                        f"{v(s['exact_f1'])} {v(s['id_free_f1'])} {v(s.get('balanced_acc'))} "
                        f"{v(sh.get('exact_f1'))} {v(lo.get('exact_f1'))}")
        table("10. FINAL TEST SET (touched once, after all choices were made on dev)",
              f"{'run':44s}    n      P      R     F1  IDfree BalAcc shortF1 locatedF1", rows)

    json.dump({"dev": dev, "test": test}, open("runs/summary.json", "w"))

    # worked examples and errors to label, from the reference run
    ref = next((n for n in ("e1_full", "e2_window25", "e2_window5") if os.path.exists(f"runs/{n}/preds.jsonl")), None)
    if ref:
        P = [json.loads(l) for l in open(f"runs/{ref}/preds.jsonl")]
        small = sorted((p for p in P if 1 <= p["n_items"] <= 6 and len(p["prompt"]) < 3500), key=lambda p: len(p["prompt"]))
        picks = {"correct": next((p for p in small if p["exact_f1"] == 1), None),
                 "right_content_wrong_ids": next((p for p in small if p["exact_f1"] < 1 and p["id_free_f1"] == 1), None),
                 "partly_right": next((p for p in small if 0 < p["id_free_f1"] < 1), None),
                 "wrong": next((p for p in small if p["id_free_f1"] == 0), None)}
        json.dump({k: p for k, p in picks.items() if p}, open("runs/examples_for_paper.json", "w"), indent=1, ensure_ascii=False)
        say(f"\n11. WORKED EXAMPLES from {ref} (full prompts are in runs/examples_for_paper.json)")
        for k, p in picks.items():
            if p:
                say(f"\n  [{k}]  exact F1 {100 * p['exact_f1']:.0f}, ID-free F1 {100 * p['id_free_f1']:.0f}  site={p['site']}")
                say("  ACTION: " + p["action"].replace("\n", " ")[:200])
                say("  GOLD:   " + p["gold"].replace("\n", " / ")[:420])
                say("  MODEL:  " + p["pred"].replace("\n", " / ")[:420])
        errs = [p for p in P if p["exact_f1"] < 1]
        random.Random(0).shuffle(errs)
        with open("runs/errors_to_label.txt", "w") as f:
            f.write(f"50 errors sampled from {ref} on dev. Give each a label:\n"
                    "  A invented content   B too generic or incomplete   C misunderstood what the action does\n"
                    "  D right content, wrong ids only   E said nothing changes   F other\n\n")
            for i, p in enumerate(errs[:50], 1):
                clip = lambda t: "\n    ".join(t.split("\n")[:25]) + ("\n    ... (more lines)" if t.count("\n") >= 25 else "")
                f.write(f"--- error {i}  uid={p['uid']}  site={p['site']}  located={p['located']}  long_answer={p['long_answer']}"
                        f"  exactF1={100 * p['exact_f1']:.0f}  idfreeF1={100 * p['id_free_f1']:.0f}\n"
                        f"ACTION: {p['action']}\nGOLD:\n    {clip(p['gold'])}\nMODEL:\n    {clip(p['pred'])}\nLABEL: \n\n")
        nc = [p for p in P if not p["no_change"] and all(x.strip() in ("", "None") or x.strip().endswith(":")
                                                         for x in p["pred"].split("</think>")[-1].split("\n"))]
        say(f"\n12. 'SAYS NOTHING CHANGES' ERRORS in {ref}: {len(nc)} of {sum(not p['no_change'] for p in P)} changing transitions; "
            f"{sum(p['long_answer'] for p in nc)} of those have long answers, "
            f"{sum(not p['located'] for p in nc)} are fallback actions")
    open("runs/summary.txt", "w").write("\n".join(OUT) + "\n")
    say("\nSaved: runs/summary.txt, runs/summary.json, runs/examples_for_paper.json, runs/errors_to_label.txt")
    if os.environ.get("WEBWM_BACKUP"):
        import subprocess, sys
        r = subprocess.run([sys.executable, "backup.py", "push", "runs", os.environ["WEBWM_BACKUP"]],
                           capture_output=True, text=True)
        print(((r.stdout + r.stderr).strip().splitlines() or [""])[-1][:200])


if __name__ == "__main__":
    main()
