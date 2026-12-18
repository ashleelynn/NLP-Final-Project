"""Evaluate an untrained model, or fine-tune one with LoRA, for web page state prediction.

Examples
  python run_model.py --mode zeroshot --out runs/b_zeroshot
  python run_model.py --mode zeroshot --shots 2 --out runs/b_twoshot
  python run_model.py --mode train --context full --out runs/e1_full
  python run_model.py --mode train --context window5 --out runs/e2_window5
  python run_model.py --mode eval_adapter --adapter runs/e1_full/adapter --context full --eval_split test --out runs/e1_full

Every run writes into its --out folder:
  metrics.json  (metrics_test.json for the test split)   scores, breakdowns, timing
  preds.jsonl   (preds_test.jsonl)                        every prompt, prediction and gold answer
  adapter/                                               the trained LoRA weights (train mode)
"""
import argparse, json, math, os, random, time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from metrics import breakdowns, exact_prf, id_free_key, id_free_prf, score_all
from wm_common import SYSTEM, SYSTEM_RATIONALE, acted_line, make_page, model_path, user_text, window

LONG_ANSWER_TOKENS = 768          # answers longer than this are "long" (and are left out of training)
OOM = getattr(torch, "OutOfMemoryError", RuntimeError)


def read(split, n=None, seed=0):
    rows = [json.loads(l) for l in open(f"data/{split}.jsonl")]
    if n and n < len(rows):
        random.Random(seed).shuffle(rows)
        rows = rows[:n]
    return rows


def target_text(row, rationale=False):
    if rationale and row.get("rationale"):
        return row["rationale"] + "\n</think>\n\n" + row["target"]
    return row["target"]


class Prompts:
    """Turns a data row into token ids, shrinking the page if it does not fit."""

    def __init__(self, tok, context, max_len, shot_rows=(), system=SYSTEM):
        self.tok, self.context, self.max_len, self.system = tok, context, max_len, system
        self.shots = []
        for r in shot_rows:
            self.shots += [
                {"role": "user", "content": user_text(r, make_page(r["page"], r["action"], context))},
                {"role": "assistant", "content": r["target"]},
            ]

    def _encode(self, row, page_text):
        msgs = [{"role": "system", "content": self.system}] + self.shots
        msgs.append({"role": "user", "content": user_text(row, page_text)})
        text = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def prompt(self, row, reserve):
        """Returns (prompt ids that leave `reserve` tokens for the answer, was the page cut?)."""
        budget = max(64, self.max_len - reserve)
        page = make_page(row["page"], row["action"], self.context)
        ids = self._encode(row, page)
        if len(ids) <= budget:
            return ids, False
        if not page:
            return ids[-budget:], True
        # Too long: keep the largest window around the acted-on element that fits.
        lines = page.split("\n")
        center = acted_line(lines, row["action"])
        lo, hi = 0, len(lines)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if len(self._encode(row, "\n".join(window(lines, center, mid)))) <= budget:
                lo = mid
            else:
                hi = mid - 1
        return self._encode(row, "\n".join(window(lines, center, lo)))[-budget:], True


def pick_shots(train_rows):
    """Two short worked examples for the few-shot baseline: one with changes, one without."""
    short = [r for r in train_rows if len(r["page"]) < 1500]
    a = next(r for r in short if 1 <= r["n_items"] <= 4)
    b = next(r for r in short if r["no_change"])
    return [a, b]


def eos_ids_of(model, tok):
    ids = set()
    e = getattr(model.generation_config, "eos_token_id", None)
    ids.update(e if isinstance(e, (list, tuple)) else [e])
    ids.add(tok.eos_token_id)
    if "<|im_end|>" in tok.get_vocab():
        ids.add(tok.convert_tokens_to_ids("<|im_end|>"))
    return {i for i in ids if i is not None}


def annotate(rows, tok, seen_keys):
    """Adds the fields the score breakdowns need."""
    for r in rows:
        n_tok = len(tok(r["target"], add_special_tokens=False)["input_ids"]) + 1
        r["answer_tokens"] = n_tok
        r["long_answer"] = n_tok > LONG_ANSWER_TOKENS
        r["answer_seen"] = id_free_key(r["target"]) in seen_keys
    return rows


@torch.no_grad()
def generate(model, tok, prompts, rows, cap, bs, device, eos_ids, label="eval"):
    """Greedy decoding. Returns predictions, whether each hit the token cap, whether its page was cut, prompts.

    The prompt may use the whole input budget (max_len); the answer is generated on top of it."""
    model.eval()
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["page"]))  # similar lengths together
    preds, capped = [None] * len(rows), [False] * len(rows)
    cut, texts = [False] * len(rows), [None] * len(rows)
    t0, i, done_batches = time.time(), 0, 0
    while i < len(order):
        idx = order[i:i + bs]
        enc = [prompts.prompt(rows[j], 0) for j in idx]
        ids = [e[0] for e in enc]
        width = max(len(x) for x in ids)
        inp = torch.full((len(ids), width), tok.pad_token_id)
        att = torch.zeros((len(ids), width), dtype=torch.long)
        for k, x in enumerate(ids):
            inp[k, width - len(x):] = torch.tensor(x)
            att[k, width - len(x):] = 1
        try:
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                gen = model.generate(input_ids=inp.to(device), attention_mask=att.to(device),
                                     max_new_tokens=cap, do_sample=False, pad_token_id=tok.pad_token_id)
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
            cut[j] = enc[k][1]
            texts[j] = tok.decode(ids[k], skip_special_tokens=False)
        i += len(idx)
        done_batches += 1
        if done_batches % 5 == 1 or i >= len(order):
            print(f"  {label} {i}/{len(order)}  {time.time() - t0:.0f}s", flush=True)
    return preds, capped, cut, texts, bs


def train(model, tok, prompts, rows, a, device):
    eos = tok.convert_tokens_to_ids("<|im_end|>") if "<|im_end|>" in tok.get_vocab() else tok.eos_token_id
    data, skipped, n_cut = [], 0, 0
    for r in rows:
        tgt = tok(target_text(r, a.rationale), add_special_tokens=False)["input_ids"] + [eos]
        if len(tgt) > a.max_target:
            skipped += 1
            continue
        p, was_cut = prompts.prompt(r, len(tgt))
        n_cut += was_cut
        data.append((p + tgt, [-100] * len(p) + tgt))
    print(f"training examples: {len(data)}  (skipped {skipped} with answers over {a.max_target} tokens; "
          f"{n_cut} pages cut to fit {a.max_len} tokens)", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps_total = math.ceil(len(data) / (a.bs * a.accum)) * a.epochs
    warm = max(1, int(0.03 * steps_total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps_total - s) / max(1, steps_total - warm)))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    step, seen_tokens, t0, log, oom_skipped = 0, 0, time.time(), [], 0
    run_loss, run_n = 0.0, 0
    for ep in range(a.epochs):
        model.train()
        random.Random(a.seed + ep).shuffle(data)
        opt.zero_grad()
        for b in range(0, len(data), a.bs):
            batch = data[b:b + a.bs]
            width = max(len(x[0]) for x in batch)
            inp = torch.full((len(batch), width), tok.pad_token_id)
            lab = torch.full((len(batch), width), -100)
            att = torch.zeros((len(batch), width), dtype=torch.long)
            for k, (x, y) in enumerate(batch):
                inp[k, :len(x)] = torch.tensor(x)
                lab[k, :len(y)] = torch.tensor(y)
                att[k, :len(x)] = 1
            try:
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    loss = model(input_ids=inp.to(device), attention_mask=att.to(device), labels=lab.to(device)).loss
                scaler.scale(loss / a.accum).backward()
                run_loss += loss.item()
                run_n += 1
                seen_tokens += int(att.sum())
            except OOM:
                if device != "cuda":
                    raise
                oom_skipped += len(batch)
                del inp, lab, att
                torch.cuda.empty_cache()
                print(f"  out of GPU memory on a {width}-token example; skipped ({oom_skipped} so far)", flush=True)
            if (b // a.bs + 1) % a.accum == 0 or b + a.bs >= len(data):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sched.step()
                step += 1
                if step % a.log_every == 0 or step == steps_total:
                    rate = seen_tokens / (time.time() - t0)
                    mean_loss = run_loss / max(run_n, 1)
                    print(f"epoch {ep + 1} step {step}/{steps_total} loss {mean_loss:.4f} {rate:.0f} tokens/s", flush=True)
                    log.append({"step": step, "loss": round(mean_loss, 4)})
                    run_loss, run_n = 0.0, 0
    return {"train_examples": len(data), "skipped_long_answers": skipped, "pages_cut_to_fit": n_cut,
            "skipped_out_of_memory": oom_skipped, "steps": step,
            "train_minutes": round((time.time() - t0) / 60, 1),
            "tokens_per_second": round(seen_tokens / (time.time() - t0)), "loss_log": log}


def score_and_save(a, result, eval_rows, preds, capped, cut, texts, extended=None):
    """Scores the predictions, writes metrics and predictions, prints the headline numbers."""
    golds = [r["target"] for r in eval_rows]
    result["scores"] = score_all(preds, golds)
    result["breakdowns"] = breakdowns(eval_rows, preds)
    result["eval"] = dict(result.get("eval", {}),
                          hit_token_cap_pct=round(100 * sum(capped) / len(capped), 1),
                          pages_cut_pct=round(100 * sum(cut) / len(cut), 1))
    if extended is not None:
        result["scores_extended_budget"] = score_all(extended, golds)
        result["breakdowns_extended_budget"] = breakdowns(eval_rows, extended)
    suffix = "" if a.eval_split == "dev" else "_" + a.eval_split
    with open(os.path.join(a.out, f"preds{suffix}.jsonl"), "w") as f:
        for i, (r, p) in enumerate(zip(eval_rows, preds)):
            rec = {"uid": r["uid"], "task_id": r["task_id"], "site": r["site"], "action": r["action"],
                   "action_type": r["action_type"], "located": r["located"], "long_answer": r["long_answer"],
                   "answer_seen": r["answer_seen"], "n_items": r["n_items"], "no_change": r["no_change"],
                   "page_cut": cut[i], "hit_token_cap": capped[i],
                   "exact_f1": round(exact_prf(p, r["target"])[2], 4),
                   "id_free_f1": round(id_free_prf(p, r["target"])[2], 4),
                   "gold": r["target"], "pred": p, "prompt": texts[i]}
            if extended is not None and extended[i] != p:
                rec["pred_extended_budget"] = extended[i]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    json.dump(result, open(os.path.join(a.out, f"metrics{suffix}.json"), "w"), indent=2)
    print("SCORES", json.dumps(result["scores"]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["zeroshot", "train", "eval_adapter"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--context", default="full", help="full | none | window5 | window25")
    ap.add_argument("--adapter", default=None, help="saved LoRA folder, for --mode eval_adapter")
    ap.add_argument("--shots", type=int, default=0, choices=[0, 2])
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--max_target", type=int, default=LONG_ANSWER_TOKENS)
    ap.add_argument("--max_new_tokens", type=int, default=LONG_ANSWER_TOKENS)
    ap.add_argument("--extend_budget", type=int, default=0,
                    help="re-decode answers that hit the token cap with this larger cap (0 = off)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--train_n", type=int, default=None, help="use only this many training rows")
    ap.add_argument("--train_frac", type=float, default=1.0, help="use this share of the training tasks")
    ap.add_argument("--exclude_site", default=None, help="leave this website out of training")
    ap.add_argument("--extra_train", action="store_true", help="add data/train_extra.jsonl to training")
    ap.add_argument("--rationale", action="store_true", help="train the model to write a rationale first")
    ap.add_argument("--grad_ckpt", action="store_true", help="save GPU memory during training (slower)")
    ap.add_argument("--eval_split", default="dev", choices=["dev", "test"])
    ap.add_argument("--eval_n", type=int, default=0, help="0 = the whole split")
    ap.add_argument("--eval_bs", type=int, default=16)
    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip_if_done", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    suffix = "" if a.eval_split == "dev" else "_" + a.eval_split
    if a.skip_if_done and os.path.exists(os.path.join(a.out, f"metrics{suffix}.json")):
        print(f"already done: {a.out} ({a.eval_split})")
        return

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    src = model_path(a.model)                      # a local copy when the session has no internet
    tok = AutoTokenizer.from_pretrained(src)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.float32).to(device)
    eos_ids = eos_ids_of(model, tok)

    all_train = read("train")
    train_rows = list(all_train)
    if a.exclude_site:
        train_rows = [r for r in train_rows if r["site"] != a.exclude_site]
    if a.train_frac < 1.0:
        tasks = sorted({r["task_id"] for r in train_rows})
        random.Random(a.seed).shuffle(tasks)          # nested: the 25% tasks are inside the 50% tasks
        keep = set(tasks[: max(1, int(round(a.train_frac * len(tasks))))])
        train_rows = [r for r in train_rows if r["task_id"] in keep]
    if a.extra_train:
        train_rows += [json.loads(l) for l in open("data/train_extra.jsonl")]
    if a.train_n and a.train_n < len(train_rows):
        random.Random(a.seed).shuffle(train_rows)
        train_rows = train_rows[: a.train_n]

    eval_rows = read(a.eval_split, a.eval_n, a.seed)
    system = SYSTEM_RATIONALE if a.rationale else SYSTEM
    prompts = Prompts(tok, a.context, a.max_len, pick_shots(all_train) if a.shots else (), system)
    result = {"args": vars(a), "device": device,
              "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
              "train_rows_available": len(train_rows), "train_tasks": len({r["task_id"] for r in train_rows})}

    if a.mode == "train":
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(
            r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        model.print_trainable_parameters()
        if a.grad_ckpt:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
            model.config.use_cache = False
        result["training"] = train(model, tok, prompts, train_rows, a, device)
        model.save_pretrained(os.path.join(a.out, "adapter"))
        if a.grad_ckpt:
            model.gradient_checkpointing_disable()
            model.config.use_cache = True
        model = model.merge_and_unload()               # fold the LoRA weights in: faster decoding
    elif a.mode == "eval_adapter":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter).to(device).merge_and_unload()

    # "seen" = the same answer (ignoring ids and order) was in this model's training rows
    seen = {id_free_key(r["target"]) for r in (train_rows if a.mode != "zeroshot" else all_train)}
    annotate(eval_rows, tok, seen)

    t0 = time.time()
    preds, capped, cut, texts, bs_used = generate(model, tok, prompts, eval_rows, a.max_new_tokens,
                                                  a.eval_bs, device, eos_ids)
    extended = None
    if a.extend_budget and any(capped):
        idx = [i for i, c in enumerate(capped) if c]
        print(f"re-decoding {len(idx)} answers that hit the {a.max_new_tokens}-token cap "
              f"with a {a.extend_budget}-token cap", flush=True)
        p2, _, _, _, _ = generate(model, tok, prompts, [eval_rows[i] for i in idx], a.extend_budget,
                                  max(1, bs_used // 2), device, eos_ids, label="extended")
        extended = list(preds)
        for i, p in zip(idx, p2):
            extended[i] = p
    result["eval"] = {"minutes": round((time.time() - t0) / 60, 1), "eval_batch_size": bs_used}
    score_and_save(a, result, eval_rows, preds, capped, cut, texts, extended)


if __name__ == "__main__":
    main()
