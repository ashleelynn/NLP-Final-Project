"""Zero-shot evaluation and LoRA fine-tuning for web page state prediction.

Examples
  # untrained model, no examples in the prompt
  python run_model.py --mode zeroshot --eval_n 200 --out runs/zeroshot
  # untrained model, two worked examples in the prompt
  python run_model.py --mode zeroshot --shots 2 --eval_n 200 --out runs/twoshot
  # experiment E1: fine-tune the 0.5B model on full pages
  python run_model.py --mode train --context full --epochs 2 --out runs/e1_full
  # experiment E2: same, but the model only sees 5 lines either side of the clicked item
  python run_model.py --mode train --context window5 --epochs 2 --out runs/e2_window5
"""
import argparse, json, math, os, random, time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from metrics import score_all
from wm_common import SYSTEM, acted_line, make_page, user_text, window


def read(split, n=None, seed=0):
    rows = [json.loads(l) for l in open(f"data/{split}.jsonl")]
    if n and n < len(rows):
        random.Random(seed).shuffle(rows)
        rows = rows[:n]
    return rows


class Prompts:
    """Turns a data row into token ids, shrinking the page if it does not fit."""

    def __init__(self, tok, context, max_len, shot_rows=()):
        self.tok, self.context, self.max_len = tok, context, max_len
        self.shots = []
        for r in shot_rows:
            self.shots += [
                {"role": "user", "content": user_text(r, make_page(r["page"], r["action"], context))},
                {"role": "assistant", "content": r["target"]},
            ]

    def _encode(self, row, page_text):
        msgs = [{"role": "system", "content": SYSTEM}] + self.shots
        msgs.append({"role": "user", "content": user_text(row, page_text)})
        text = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def prompt(self, row, reserve):
        """Prompt ids that leave `reserve` tokens for the answer."""
        budget = self.max_len - reserve
        page = make_page(row["page"], row["action"], self.context)
        ids = self._encode(row, page)
        if len(ids) <= budget or not page:
            return ids[-budget:] if len(ids) > budget else ids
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
        return self._encode(row, "\n".join(window(lines, center, lo)))[-budget:]


def pick_shots(train_rows):
    """Two short worked examples for the few-shot baseline: one with changes, one without."""
    short = [r for r in train_rows if len(r["page"]) < 1500]
    a = next(r for r in short if 1 <= r["n_items"] <= 4)
    b = next(r for r in short if r["no_change"])
    return [a, b]


@torch.no_grad()
def evaluate(model, tok, prompts, rows, max_new_tokens, bs, device, log_every=5):
    model.eval()
    tok.padding_side = "left"
    preds, t0 = [], time.time()
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["page"]))  # similar lengths together
    out = [None] * len(rows)
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        ids = [prompts.prompt(rows[i], max_new_tokens) for i in idx]
        width = max(len(x) for x in ids)
        inp = torch.full((len(ids), width), tok.pad_token_id)
        att = torch.zeros((len(ids), width), dtype=torch.long)
        for k, x in enumerate(ids):
            inp[k, width - len(x):] = torch.tensor(x)
            att[k, width - len(x):] = 1
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            gen = model.generate(input_ids=inp.to(device), attention_mask=att.to(device),
                                 max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for k, i in enumerate(idx):
            out[i] = tok.decode(gen[k, width:], skip_special_tokens=True).strip()
        if (b // bs) % log_every == 0:
            print(f"  eval {min(b + bs, len(order))}/{len(order)}  {time.time() - t0:.0f}s", flush=True)
    return out


def train(model, tok, prompts, rows, a, device):
    eos = tok.convert_tokens_to_ids("<|im_end|>") if "<|im_end|>" in tok.get_vocab() else tok.eos_token_id
    data, skipped = [], 0
    for r in rows:
        tgt = tok(r["target"], add_special_tokens=False)["input_ids"] + [eos]
        if len(tgt) > a.max_target:
            skipped += 1
            continue
        p = prompts.prompt(r, len(tgt))
        data.append((p + tgt, [-100] * len(p) + tgt))
    print(f"training examples: {len(data)}  (skipped {skipped} with answers over {a.max_target} tokens)")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps_total = math.ceil(len(data) / (a.bs * a.accum)) * a.epochs
    warm = max(1, int(0.03 * steps_total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps_total - s) / max(1, steps_total - warm)))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    step, seen_tokens, t0, log = 0, 0, time.time(), []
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
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(input_ids=inp.to(device), attention_mask=att.to(device), labels=lab.to(device)).loss
            scaler.scale(loss / a.accum).backward()
            seen_tokens += int(att.sum())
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
                    print(f"epoch {ep + 1} step {step}/{steps_total} loss {loss.item():.4f} "
                          f"{rate:.0f} tokens/s", flush=True)
                    log.append({"step": step, "loss": round(loss.item(), 4)})
    return {"train_examples": len(data), "skipped_long_answers": skipped, "steps": step,
            "train_minutes": round((time.time() - t0) / 60, 1),
            "tokens_per_second": round(seen_tokens / (time.time() - t0)), "loss_log": log}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["zeroshot", "train", "eval_adapter"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--context", default="full", help="full | none | window5 | window25")
    ap.add_argument("--adapter", default=None, help="saved LoRA folder, for --mode eval_adapter")
    ap.add_argument("--shots", type=int, default=0, choices=[0, 2])
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--max_target", type=int, default=768)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--train_n", type=int, default=None, help="use only this many training rows")
    ap.add_argument("--eval_split", default="dev", choices=["dev", "test"])
    ap.add_argument("--eval_n", type=int, default=200)
    ap.add_argument("--eval_bs", type=int, default=8)
    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).to(device)

    train_rows = read("train", a.train_n, a.seed)
    eval_rows = read(a.eval_split, a.eval_n, a.seed)
    prompts = Prompts(tok, a.context, a.max_len, pick_shots(read("train")) if a.shots else ())
    result = {"args": vars(a), "device": device}

    if a.mode == "train":
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(
            r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        model.print_trainable_parameters()
        result["training"] = train(model, tok, prompts, train_rows, a, device)
        model.save_pretrained(os.path.join(a.out, "adapter"))
    elif a.mode == "eval_adapter":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter).to(device)

    preds = evaluate(model, tok, prompts, eval_rows, a.max_new_tokens, a.eval_bs, device)
    result["scores"] = score_all(preds, [r["target"] for r in eval_rows])
    # Mentor feedback: separate actions whose target element we can find on the page
    # from those where the page window falls back to the top of the page.
    for name, flag in (("located", True), ("fallback", False)):
        sub = [(p, r["target"]) for p, r in zip(preds, eval_rows) if r.get("located") == flag]
        result["scores_" + name] = score_all([x[0] for x in sub], [x[1] for x in sub])
    with open(os.path.join(a.out, f"preds_{a.eval_split}.jsonl"), "w") as f:
        for r, p in zip(eval_rows, preds):
            f.write(json.dumps({"uid": r["uid"], "action": r["action"], "located": r.get("located"),
                                "gold": r["target"], "pred": p},
                               ensure_ascii=False) + "\n")
    json.dump(result, open(os.path.join(a.out, "metrics.json"), "w"), indent=2)
    print("SCORES", json.dumps(result["scores"]))


if __name__ == "__main__":
    main()
