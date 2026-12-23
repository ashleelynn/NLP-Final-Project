# Small Fine-Tuned World Models for Web Pages

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-LoRA-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-Hugging_Face-FFD21E?logo=huggingface&logoColor=white)
![PEFT](https://img.shields.io/badge/PEFT-Hugging_Face-FFD21E?logo=huggingface&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)

![AWS](https://img.shields.io/badge/AWS-SageMaker-FF9900)
![Colab](https://img.shields.io/badge/Google_Colab-notebooks-F9AB00?logo=googlecolab&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-notebooks-20BEFF?logo=kaggle&logoColor=white)
![Model](https://img.shields.io/badge/Model-Qwen2.5_0.5B_%7C_1.5B-5B3CC4)
![Data](https://img.shields.io/badge/Data-WebArena-2EA44F)

We fine-tune small language models to predict how a web page changes after an action, and measure how much of the page they need to see.

```mermaid
flowchart LR
    A["Objective, page<br/>and action"] --> B["Page context<br/>(none to full)"]
    B --> C["Qwen2.5<br/>+ LoRA"]
    C --> D["Predicted<br/>page changes"]
    D --> E["F1 and change<br/>detection"]
    E --> F["Error analysis"]
```

## Overview

Web agents act without knowing what an action will do, and some actions, such as submitting an order, cannot be undone. A world model predicts the result first. Published web world models range from 1.8B to over 100B parameters, and usually read the whole page.

We build on [RLVR-World](https://arxiv.org/abs/2505.13934) (NeurIPS 2025) and its [WebArena transitions](https://huggingface.co/datasets/thuml/webarena-world-model-cot), and ask:

1. Does a small fine-tuned model beat trivial and untrained baselines on unseen tasks?
2. How much of the page does it need?
3. How much does tripling the model size help?

Read the full paper: [Predicting the Effects of Web Actions with Small Language Models](<Final Draft/Final_Draft_NLP_Project.pdf>).

## Results

On 490 test transitions from 62 tasks not used in training or development:

| Model | Exact F1 | ID-free F1 | Balanced accuracy |
|---|---|---|---|
| Always "no change" | 28.6 | 28.6 | 50.0 |
| Qwen2.5-0.5B, zero-shot | 2.8 | 3.0 | 56.7 |
| Qwen2.5-0.5B, two-shot | 16.0 | 17.9 | 56.1 |
| 0.5B + LoRA, no page | 35.8 | 54.0 | 78.6 |
| 0.5B + LoRA, ±5 lines | 50.4 | 59.2 | 87.1 |
| 0.5B + LoRA, ±25 lines | 54.6 | 61.6 | 86.3 |
| 0.5B + LoRA, full page | 54.5 | 60.9 | 92.3 |
| 1.5B + LoRA, ±25 lines | 55.8 | 63.0 | 91.8 |
| **1.5B + LoRA, full page** | **55.9** | **63.3** | **93.1** |
| RLVR-World, 1.8B (reference)\* | 55.0 | 63.1 | 75.6 |

\* Its training data includes our evaluation tasks, so it is a reference point, not a fair competitor. Bold marks our best scores.

- **Small models work.** The 0.5B model trains only 8.8M parameters and scores close to the 1.8B reference.
- **25 lines are nearly enough.** A window of 25 lines on each side of the target element matches the full page on exact F1, but misses more page changes.
- **Size helps a little.** The 1.5B model gains 1.4 points on test with the full page; the 95% interval includes zero (−0.1 to 3.2).
- **Skill is tied to known sites.** On a website held out of training, the 0.5B model scores only 2 to 7 points above "no change".
- **Large changes remain hard.** Development F1 falls to 8.8 when the reference answer exceeds 768 tokens.

Each configuration was trained with one random seed. A separate run on AWS gave similar scores; see [`results-ashlee-aws/`](results-ashlee-aws/README.md).

## Quick start

A GPU is recommended. The scripts download the data and base models.

```bash
git clone https://github.com/ashleelynn/NLP-Final-Project.git
cd "NLP-Final-Project/FINAL CODE/Project Code"
pip install torch transformers peft datasets pandas pyarrow huggingface_hub

python prepare_data.py --extra    # download, clean and split by task
python run_all.py --part 1        # baselines, page context, model size, test scores
python run_all.py --part 2        # held-out sites, data amount, reference model, rationale
python summarize.py               # result tables
```

To train only the main model (0.5B, full page), run this after `prepare_data.py`:

```bash
python run_model.py --mode train --context full --out runs/e1_full
```

To run the notebooks on AWS GPUs, see [`aws/README.md`](aws/README.md).

## Data

The released data has 6,410 transitions from five self-hosted sites: a shop, its admin panel, GitLab, a forum and a map. We remove 632 rows whose action is an error message and 984 duplicates, then split **by task** so that no task appears in two sets.

| Split | Transitions | Tasks |
|---|---|---|
| Train | 3,773 | 492 |
| Development | 531 | 61 |
| Test | 490 | 62 |

## Repository structure

| Path | Contents |
|---|---|
| [`FINAL CODE/Project Code/`](<FINAL CODE/Project Code/README.md>) | Final code: data, training, scoring, analysis and notebooks |
| [`Final Draft/`](<Final Draft/>) | Final paper |
| [`Lynsey Results Report/`](<Lynsey Results Report/>) | Earlier report draft and LaTeX source |
| [`results-ashlee-aws/`](results-ashlee-aws/README.md) | Code, logs and scores from the AWS run |
| [`aws/`](aws/README.md) | Scripts to run the notebooks on AWS GPUs |
| [`notebooks/`](notebooks/), [`src/`](src/) | Notebooks used by the AWS scripts, and the milestone code |
| [`submissions/`](submissions/) | Proposal and milestone PDFs |

## Authors

**Ashlee Chae** (alc2339@columbia.edu) and **Lynsey Overturf** (lro2118@columbia.edu)

Final project for Columbia COMS 4705, Natural Language Processing, Fall 2026. TA mentor: Rishika Mamidibathula.

## References

- Chae et al. *Web Agents with World Models.* ICLR 2025.
- Wu et al. *RLVR-World: Training World Models with Reinforcement Learning.* NeurIPS 2025.
- Zhou et al. *WebArena: A Realistic Web Environment for Building Autonomous Agents.* ICLR 2024.
- Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
