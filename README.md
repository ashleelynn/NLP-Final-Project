# Small Fine-Tuned World Models for Web Pages

Columbia COMS 4705 (Natural Language Processing), Fall 2026 final project.

**Ashlee Chae** (alc2339@columbia.edu) · **Lynsey Overturf** (lro2118@columbia.edu)
**TA Mentor:** Rishika Mamidibathula

## Overview

Web agents often act without knowing what their action will do to a page. We fine-tune
small language models (Qwen2.5-0.5B / 1.5B) with LoRA to predict which items of a page's
accessibility tree an action adds, updates or deletes, following the task and metric of
RLVR-World (Wu et al., NeurIPS 2025).

Three questions:
- **Q1:** does fine-tuning beat trivial and zero-shot baselines?
- **Q2:** how much page context is needed (none / 5 lines / 25 lines / full page)?
- **Q3:** how does accuracy change between 0.5B and 1.5B?

## Milestone result

| Method | Exact F1 | ID-free F1 | Change det. |
|---|---|---|---|
| No change | 25.7 | 25.7 | 5.5 |
| Qwen2.5-0.5B zero-shot | 2.2 | 2.3 | 23.0 |
| Qwen2.5-0.5B 2-shot | 15.6 | 17.7 | 90.5 |
| **Qwen2.5-0.5B + LoRA (E1, full page)** | **50.3** | **58.5** | **84.0** |

(200 dev transitions; E1 fine-tuned 2 epochs, ~41 min on one T4.)

## Layout

```
.
├── notebooks/
│   └── WebWM_Colab.ipynb      # end-to-end milestone run (Colab, T4)
├── src/
│   ├── metrics.py             # exact + ID-free F1, change detection
│   ├── wm_common.py           # prompt + page-context variants (E2)
│   ├── prepare_data.py        # download, clean, split by task
│   ├── baseline_nochange.py   # trivial baseline
│   └── run_model.py           # zero-shot / LoRA train / adapter eval
└── submissions/
    ├── proposal.pdf           # project proposal
    └── milestone.pdf          # project milestone
```

## Quick start

### In Colab
Open `notebooks/WebWM_Colab.ipynb`, set a T4 runtime, then Run all.
The notebook writes the `src/` files to the Colab working dir via `%%writefile`,
then runs baselines, zero-shot, and E1 fine-tuning end-to-end.

### On AWS GPUs
`aws/webwm.sh launch all` runs each notebook on its own GPU instance and saves results to S3.
See [`aws/README.md`](aws/README.md) for setup, and for the cost and time of each GPU type.

### Locally (GPU recommended)
```bash
pip install torch transformers peft pandas huggingface_hub
cd src
python prepare_data.py                                           # downloads + splits
python baseline_nochange.py
python run_model.py --mode zeroshot --eval_n 200 --out runs/zeroshot
python run_model.py --mode zeroshot --shots 2 --eval_n 200 --out runs/twoshot
python run_model.py --mode train --context full --epochs 2 \
    --bs 1 --accum 8 --out runs/e1_full                          # ~40 min on T4
```

## Experiments

- **E1** – 0.5B, full page (milestone, done).
- **E2** – 0.5B, context ∈ {none, window5, window25, full}, located vs fallback split.
- **E3** – 1.5B on full-page + best window from E2.
- **E4** – 25% / 50% / 100% of training data (scaling).

## Data

RLVR-World's processed WebArena transitions ([`thuml/webarena-world-model-cot`](https://huggingface.co/datasets/thuml/webarena-world-model-cot))
on five self-hosted sites (shopping, shopping admin, GitLab, Reddit clone, OpenStreetMap).
After dedup and filtering, split 80/10/10 **by task** into 3,773 train / 531 dev / 490 test.

## References

- Chae et al. *Web Agents with World Models.* ICLR 2025.
- Wu et al. *RLVR-World: Training World Models with Reinforcement Learning.* NeurIPS 2025.
- Zhou et al. *WebArena.* ICLR 2024.
- Hu et al. *LoRA.* ICLR 2022.
