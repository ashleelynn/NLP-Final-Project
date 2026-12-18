"""Reference point: the RLVR-World authors' released supervised model, scored on our split.

It is run with the authors' own prompt (their long instruction header) and writes a rationale
before its answer. It was trained on almost all of these transitions, including the tasks in
our dev and test splits, so its score is an upper reference, not a fair competitor.

Run: python run_authors_model.py --out runs/x_authors
"""
import argparse, json, os, time
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from metrics import id_free_key
from prepare_data import load
from run_model import annotate, eos_ids_of, read, score_and_save, OOM
from wm_common import model_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="thuml/webarena-world-model-sft")
    ap.add_argument("--local_dir", default=None)
    ap.add_argument("--eval_split", default="dev", choices=["dev", "test"])
    ap.add_argument("--eval_n", type=int, default=0)
    ap.add_argument("--eval_bs", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=1280)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip_if_done", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.extend_budget, a.mode, a.context = 0, "authors_model", "authors_prompt"
    suffix = "" if a.eval_split == "dev" else "_" + a.eval_split
    if a.skip_if_done and os.path.exists(os.path.join(a.out, f"metrics{suffix}.json")):
        print(f"already done: {a.out} ({a.eval_split})")
        return
    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rows = read(a.eval_split, a.eval_n, a.seed)
    df = load(a.local_dir)                       # same row order as prepare_data, so uid indexes it
    qtok = AutoTokenizer.from_pretrained(model_path("Qwen/Qwen2.5-0.5B-Instruct"))   # only to flag long answers consistently
    annotate(rows, qtok, {id_free_key(r["target"]) for r in read("train")})

    src = model_path(a.model)
    tok = AutoTokenizer.from_pretrained(src)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        src, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device)
    model.eval()
    eos_ids = eos_ids_of(model, tok)

    def prompt_ids(row):
        msgs = [{"role": m["role"], "content": m["content"]} for m in df.loc[row["uid"], "prompt"]]
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return tok(text, add_special_tokens=False)["input_ids"]

    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["page"]))
    preds, capped = [None] * len(rows), [False] * len(rows)
    texts, cut = [None] * len(rows), [False] * len(rows)
    t0, i, bs, nb = time.time(), 0, a.eval_bs, 0
    with torch.no_grad():
        while i < len(order):
            idx = order[i:i + bs]
            ids = [prompt_ids(rows[j]) for j in idx]
            width = max(len(x) for x in ids)
            inp = torch.full((len(ids), width), tok.pad_token_id)
            att = torch.zeros((len(ids), width), dtype=torch.long)
            for k, x in enumerate(ids):
                inp[k, width - len(x):] = torch.tensor(x)
                att[k, width - len(x):] = 1
            try:
                gen = model.generate(input_ids=inp.to(device), attention_mask=att.to(device),
                                     max_new_tokens=a.max_new_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
            except OOM:
                if device != "cuda" or bs == 1:
                    raise
                torch.cuda.empty_cache()
                bs = max(1, bs // 2)
                print(f"  out of GPU memory, retrying with batch size {bs}", flush=True)
                continue
            for k, j in enumerate(idx):
                new = gen[k, width:].tolist()
                capped[j] = not any(t in eos_ids for t in new)
                preds[j] = tok.decode(new, skip_special_tokens=True).strip()
                texts[j] = tok.decode(ids[k], skip_special_tokens=False)
            i += len(idx)
            nb += 1
            if nb % 5 == 1 or i >= len(order):
                print(f"  eval {i}/{len(order)}  {time.time() - t0:.0f}s", flush=True)

    result = {"args": vars(a), "device": device,
              "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
              "note": "authors' model; trained on tasks in our dev/test splits; uses the authors' prompt",
              "eval": {"minutes": round((time.time() - t0) / 60, 1), "eval_batch_size": bs}}
    score_and_save(a, result, rows, preds, capped, cut, texts)


if __name__ == "__main__":
    main()
