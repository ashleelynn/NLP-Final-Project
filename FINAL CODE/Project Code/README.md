# Predicting the Effects of Web Actions with Small Language Models (COMS 4705 final project code)

Code only. No data and no model weights are included; the scripts download both.

## Files

| File | What it does |
|---|---|
| `prepare_data.py` | Downloads the RLVR-World release of the WebArena transitions, removes error-message "actions" and duplicate (page, action) pairs, splits by task into train / dev / test, and optionally builds the extra training rows from the larger original release. |
| `wm_common.py` | The prompt text and the page-context variants (full page, k-line window, no page). |
| `run_model.py` | Zero-shot and two-shot baselines, LoRA fine-tuning, greedy decoding and scoring. One run = one call. |
| `run_authors_model.py` | Scores the RLVR-World authors' released model on our splits with its own prompt. |
| `metrics.py` | Exact F1 (reimplementation of RLVR-World's scorer), ID-free F1 with multiset matching, balanced accuracy, and all breakdowns. |
| `run_all.py` | Runs every experiment in order (`--part 1` main runs, `--part 2` supporting runs). |
| `summarize.py` | Prints the result tables from the saved `metrics.json` files. |
| `backup.py` | Copies results to Cloud Storage and fetches models from it (used on Colab Enterprise, which had no internet access). |
| `kaggle_run_cell.py` | The run cell used on Kaggle for part 2. It patches `run_model.py` to turn on gradient checkpointing on GPUs under 20 GB and to skip an example cleanly if it runs out of memory. |
| `analysis/bootstrap.py` | Task-level bootstrap confidence intervals from the saved predictions (part 1 runs). |
| `analysis/bootstrap_part2.py` | The same for the part 2 runs, with paired differences from E1 and from the no-change baseline on the held-out website's pages. |
| `analysis/verify_part2.py` | Re-scores the part 2 prediction files and compares them with the saved metrics and with the first run's printed scores. |
| `analysis/report_checks.py`, `report_checks2.py` | Recompute statements made in the report: precision and recall per list, scores and change detection on located and fallback actions, cut pages, run settings, and the 1.5B models against the authors' model. |
| `analysis/report_checks3.py` | Exploratory analyses added after the results were known: missed changes on clicks, seen and unseen answers with difficulty controlled, credit for `None` entries, precision and recall over lines against the authors' model, identical prompts. |
| `analysis/context_chart_numbers.py` | The numbers of the report's page-context figure: F1 on located and fallback actions and missed clicks, per version. |
| `analysis/report_checks4.py` | More exploratory analyses: changing clicks split by which model predicts a change, well-formed answers of the untrained baselines, optimizer updates per run. |
| `analysis/rounding_audit.py` | Lists printed one-decimal scores that differ from the correctly rounded value. |
| `analysis/_load.py` | Reads prediction files from a fresh `runs/` folder or from the gzipped copies in the project repository. |
| `analysis/paper_stats.py` | Extra statistics quoted in the report (answer lengths, under-generation, false "no change" counts). |
| `notebooks/` | The notebooks as run: part 1 on Colab Enterprise (NVIDIA L4), part 2 on Kaggle (Tesla T4 x2), and the part 2 rerun on Kaggle that produced the saved prediction files. They write the scripts above to disk and call `run_all.py`. |

## How to run

```bash
pip install torch transformers peft datasets pandas pyarrow huggingface_hub
python prepare_data.py --extra
python run_all.py --part 1
python run_all.py --part 2
python summarize.py
python analysis/bootstrap.py runs
python analysis/bootstrap_part2.py . runs runs part2_intervals.json
python analysis/report_checks.py . runs runs
python analysis/report_checks2.py . runs runs
python analysis/report_checks3.py . runs runs
python analysis/report_checks4.py . runs runs
python analysis/context_chart_numbers.py ..    # reads results/part1 of the project repository
```

A single run, for example the main model (0.5B, full page):

```bash
python run_model.py --mode train --context full --out runs/e1_full
```

## Notes

- All code is ours, written with help from an AI coding assistant as course policy permits. We do not use RLVR-World's code; `metrics.py` reimplements its scoring function.
- Part 2 was run twice on Kaggle with the same seed. The files of the first run were lost with the session, the second run reproduced every score exactly, and the reported intervals for part 2 come from its prediction files.
- The rationale-first run and the authors' model use a 1,280-token limit (`--max_target 1280 --max_new_tokens 1280`) instead of 768, because both write a reasoning passage before the answer. `run_all.py` sets this.
