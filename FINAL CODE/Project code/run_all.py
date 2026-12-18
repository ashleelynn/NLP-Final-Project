"""Runs every experiment for one half of the plan, in priority order, skipping what is already done.

  python run_all.py --part 1     core: baselines, E1, the three page-context runs, the bigger model, test scores
  python run_all.py --part 2     supporting: held-out websites, less data, authors' model, rationale, more data

Safe to run again after a disconnect: finished runs are skipped.
"""
import argparse, json, os, subprocess, sys, time

BIG = "Qwen/Qwen2.5-1.5B-Instruct"


def done(name, split="dev"):
    return os.path.exists(f"runs/{name}/metrics{'' if split == 'dev' else '_' + split}.json")


def f1(name):
    try:
        return json.load(open(f"runs/{name}/metrics.json"))["scores"]["exact_f1"]
    except Exception:
        return None


def backup():
    """Copies results to Cloud Storage when Google Drive is unavailable. Never stops the experiments."""
    url = os.environ.get("WEBWM_BACKUP")
    if not url:
        return
    try:
        r = subprocess.run([sys.executable, "backup.py", "push", "runs", url],
                           capture_output=True, text=True, timeout=1800)
        print("    " + ((r.stdout + r.stderr).strip().splitlines() or ["backup: no output"])[-1][:200], flush=True)
    except Exception as e:
        print("    backup failed:", str(e)[:200], flush=True)


def run(name, script, args, split="dev", smoke=None):
    if done(name, split):
        print(f"=== {name} ({split}): already done, skipping", flush=True)
        return True
    os.makedirs(f"runs/{name}", exist_ok=True)
    cmd = [sys.executable, "-u", script] + args + ["--out", f"runs/{name}", "--skip_if_done"]
    if split != "dev":
        cmd += ["--eval_split", split]
    if smoke:
        cmd += smoke
    print(f"\n=== {name} ({split}) starting {time.strftime('%H:%M:%S')}\n    {' '.join(cmd)}", flush=True)
    t0 = time.time()
    with open(f"runs/{name}/log_{split}.txt", "a") as log:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            log.write(line)
            if not any(w in line for w in ("Warning", "warn", "deprecated", "Loading weights", "it/s]")):
                print(line, end="", flush=True)
        p.wait()
    ok = p.returncode == 0 and done(name, split)
    print(f"=== {name} ({split}): {'finished' if ok else 'FAILED, see runs/%s/log_%s.txt' % (name, split)} "
          f"in {(time.time() - t0) / 60:.1f} min", flush=True)
    backup()
    return ok


def gpu_gb():
    try:
        import torch
        return torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
    except Exception:
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, required=True, choices=[1, 2])
    ap.add_argument("--smoke", action="store_true", help="tiny sizes, to test the pipeline on a CPU")
    ap.add_argument("--smoke_authors", action="store_true")
    a = ap.parse_args()
    if not all(os.path.exists(f"data/{x}.jsonl") for x in ("train", "dev", "test")):
        sys.exit("The data is missing: run the Data cell again (the download sometimes fails the first time), then this cell.")
    S, big = None, BIG
    if a.smoke:
        S = ["--eval_n", "3", "--max_new_tokens", "20", "--eval_bs", "2"]
        big = "Qwen/Qwen2.5-0.5B-Instruct"
    tr = ["--train_n", "6", "--epochs", "1", "--accum", "2", "--max_len", "400", "--max_target", "150",
          "--log_every", "1"] if a.smoke else []
    T = (S or []) + tr
    M = "run_model.py"

    if a.part == 1:
        run("b_zeroshot", M, ["--mode", "zeroshot"], smoke=S)
        run("b_twoshot", M, ["--mode", "zeroshot", "--shots", "2"], smoke=S)
        run("e1_full", M, ["--mode", "train", "--context", "full",
                           "--extend_budget", "40" if a.smoke else "4096"], smoke=T)
        for ctx in ("window25", "window5", "none"):
            run(f"e2_{ctx}", M, ["--mode", "train", "--context", ctx], smoke=T)
        # E3: the bigger model on the better of the two windows (chosen on dev F1)
        w25, w5 = f1("e2_window25"), f1("e2_window5")
        best = None if w25 is None and w5 is None else "window5" if (w5 or -1) >= (w25 or -1) else "window25"
        existing = [d for d in os.listdir("runs") if d.startswith("e3_big_window")] if os.path.isdir("runs") else []
        if existing:
            best = existing[0].replace("e3_big_", "")
        models = [("e1_full", "full", None), ("e2_window25", "window25", None),
                  ("e2_window5", "window5", None), ("e2_none", "none", None)]
        if best:
            print(f"\nbest window on dev: {best} (window25 F1 {w25}, window5 F1 {w5})", flush=True)
            run(f"e3_big_{best}", M, ["--mode", "train", "--context", best, "--model", big,
                                      "--grad_ckpt", "--eval_bs", "8"], smoke=T)
            models.append((f"e3_big_{best}", best, big))
        # final test-set scores, once, for every trained model
        run("b_zeroshot", M, ["--mode", "zeroshot"], split="test", smoke=S)
        run("b_twoshot", M, ["--mode", "zeroshot", "--shots", "2"], split="test", smoke=S)
        for name, ctx, model in models:
            if os.path.isdir(f"runs/{name}/adapter"):
                args = ["--mode", "eval_adapter", "--adapter", f"runs/{name}/adapter", "--context", ctx]
                if model:
                    args += ["--model", model, "--eval_bs", "8"]
                run(name, M, args, split="test", smoke=S)
        # optional: the bigger model on the full page, only on a GPU with enough memory
        if a.smoke or gpu_gb() >= 20:
            if run("e3_big_full", M, ["--mode", "train", "--context", "full", "--model", big,
                                      "--grad_ckpt", "--eval_bs", "8"], smoke=T):
                run("e3_big_full", M, ["--mode", "eval_adapter", "--adapter", "runs/e3_big_full/adapter",
                                       "--context", "full", "--model", big, "--eval_bs", "8"],
                    split="test", smoke=S)
        else:
            print("\nskipping e3_big_full: needs a GPU with 20 GB or more (this one has %.0f GB)" % gpu_gb())
    else:
        for site in ("reddit", "map"):
            run(f"h_holdout_{site}", M, ["--mode", "train", "--context", "full", "--exclude_site", site], smoke=T)
        for frac, tag in ((0.25, "25"), (0.5, "50")):
            run(f"e4_frac{tag}", M, ["--mode", "train", "--context", "full", "--train_frac", str(frac)], smoke=T)
        if not a.smoke or a.smoke_authors:
            run("x_authors", "run_authors_model.py", ["--max_new_tokens", "24"] if a.smoke else [],
                smoke=["--eval_n", "2", "--eval_bs", "1"] if a.smoke else None)
        run("x_moredata", M, ["--mode", "train", "--context", "full", "--extra_train"], smoke=T)
        rat = ["--mode", "train", "--context", "full", "--rationale"]
        rat += [] if a.smoke else ["--max_target", "1280", "--max_new_tokens", "1280"]
        run("x_rationale", M, rat, smoke=(S or []) + (tr[:-4] + ["--max_target", "420", "--log_every", "1"] if a.smoke else []))
        if (not a.smoke or a.smoke_authors) and a.part == 2:
            # last: the authors' model on the test split too, as the proposal said
            run("x_authors", "run_authors_model.py", ["--max_new_tokens", "24"] if a.smoke else [], split="test",
                smoke=["--eval_n", "2", "--eval_bs", "1"] if a.smoke else None)
    print("\nALL RUNS FOR PART %d ATTEMPTED. Now run the summary cell." % a.part, flush=True)


if __name__ == "__main__":
    main()
