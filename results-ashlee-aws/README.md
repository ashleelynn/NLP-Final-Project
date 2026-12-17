# Results: AWS GPU runs (Ashlee)

All three notebooks were run as Amazon SageMaker training jobs in us-east-2 on
NVIDIA A10G GPUs, finished 2026-12-17. The total GPU cost was about $14.

| Folder | Notebook | Machine | GPU time |
|---|---|---|---|
| `milestone/` | `notebooks/WebWM_Colab.ipynb` (200 dev examples) | ml.g5.4xlarge | 0.7 h |
| `part1/` | `webwm_final_part1.ipynb` | ml.g5.xlarge | 5.4 h |
| `part2/` | `webwm_final_part2.ipynb` | ml.g5.2xlarge | 3.8 h |

## Where to look

- `part1/runs/summary.txt` and `part2/runs/summary.txt` hold all the paper
  tables: dev scores, breakdowns by site, action, length and target, the
  final test set, and worked examples.
- `part1/runs/examples_for_paper.json` holds the full prompts for the worked
  examples.
- `part1/runs/errors_to_label.txt` lists errors to label by hand.
- `<part>/runs/<run>/` holds, for each run, `metrics.json` (scores),
  `preds.jsonl` and `preds_test.jsonl` (model outputs), the logs, and the LoRA
  adapter config.
- `<part>/job.log` is the full job log. The `*.py` files are the exact code
  that ran, extracted from the notebook.

Not included, to keep the repo small:

- the LoRA adapter weights (`adapter_model.safetensors`, 35 MB for 0.5B and
  74 MB for 1.5B);
- the prepared data copies, which `prepare_data.py` rebuilds from
  `thuml/webarena-world-model-cot`.

The weights are in `s3://webwm-818102020131-us-east-2/<part>/runs/<run>/adapter/`.

## Final test set (490 transitions, exact F1)

| Model | Test F1 | ID-free F1 |
|---|---|---|
| Always "no change" | 28.6 | 28.6 |
| Qwen2.5-0.5B, zero-shot | 2.6 | 2.8 |
| Qwen2.5-0.5B, two-shot | 16.3 | 18.2 |
| 0.5B LoRA, full page (E1) | 54.3 | 60.8 |
| 0.5B LoRA, 25-line window | 54.7 | 61.8 |
| 0.5B LoRA, 5-line window | 50.1 | 59.3 |
| 0.5B LoRA, no page | 36.1 | 53.5 |
| **1.5B LoRA, 25-line window** | **56.2** | **62.7** |
| 1.5B LoRA, full page | 55.8 | 62.8 |
| RLVR-World authors' model (trained on these tasks) | 55.2 | 63.5 |

The authors' model's score is from `part2/runs/x_authors/`. Its dev score
(54.5) is in the part 2 summary.
