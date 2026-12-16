# Running the notebooks on AWS GPUs

Each notebook runs on its own GPU instance. Every 5 minutes the instance copies its results to
S3 (`s3://webwm-<account>-us-east-2/<job>/`). When its work ends, the instance terminates itself.

| job | notebook | what it runs |
|---|---|---|
| `milestone` | `WebWM_Colab.ipynb` | baselines + E1 on 200 dev rows (already reported; part 1 redoes it on the full dev set) |
| `part1` | `webwm_final_part1.ipynb` | baselines, E1, E2 ×3, E3 (1.5B), test scores, and E3 on full pages if the GPU has ≥ 20 GB |
| `part2` | `webwm_final_part2.ipynb` | held-out sites ×2, E4 25/50 %, authors' model (dev + test), more data, rationale |

```bash
aws/webwm.sh check                 # plan, GPU quota, live on-demand and Spot prices
aws/webwm.sh launch all            # three g5.xlarge instances, one per notebook
aws/webwm.sh status                # what is running, latest scores per job
aws/webwm.sh fetch                 # copy all results to ./results/
aws/webwm.sh stop                  # terminate everything now (saved results stay in S3)
```

Options: `--type g6.xlarge`, `--spot`, `--max-hours 14` (a hard stop for each instance, in case a job hangs).

The scripts use the `nlp-final-project` profile and `us-east-2` (override with `AWS_PROFILE` / `AWS_REGION`).
They create one S3 bucket, an IAM role that can only use that bucket, and a security group with no inbound access.
No SSH key is needed. If you need a shell on an instance, use Session Manager.

## No EC2 GPU quota yet? Use SageMaker training jobs

New accounts start with an EC2 GPU quota of 0, and raising it needs AWS approval. SageMaker training jobs
have separate quotas, and this account already has 1 each for ml.g5.xlarge, ml.g6.xlarge and ml.g5.2xlarge, so:

```bash
aws/webwm.sh launch-sm all     # part1 on ml.g5.xlarge, part2 on ml.g5.2xlarge, milestone on ml.g6.xlarge
```

The jobs are the same and results go to the same S3 folders, so `status`, `fetch` and `stop` work for both routes.
SageMaker charges more per hour (us-east-2: ml.g6.xlarge $1.13, ml.g5.xlarge $1.26, ml.g5.2xlarge $1.52),
so all three come to about $14 and finish in about 5 h. The ml.g5.2xlarge has the same A10G GPU as the ml.g5.xlarge,
just more CPU and memory. Each job stops by itself when done, or after `--max-hours` (default 14).

## Restarting a job

`aws/webwm.sh launch part2` starts a fresh instance. It restores finished runs from S3 and skips them.
Only the run that was in progress when the instance stopped is lost. That makes `--spot` safe to use.

## Which GPU: cost vs time

The estimates scale from one measurement: E1 took ~41 min on a T4. The speed-ups for the other
GPUs are typical for small-model fp16 LoRA training plus greedy decoding. Treat every number below as ±40 %.
Prices are the us-east-2 on-demand list prices. `aws/webwm.sh check` prints the live price and today's Spot price.

| instance | GPU (memory) | $/h | speed vs T4 | milestone | part1 | part2 | total cost | finished after (3 in parallel) |
|---|---|---|---|---|---|---|---|---|
| g4dn.xlarge | T4 (16 GB) | 0.53 | 1× | 1.0 h | 6 h* | 11 h | ~$9.50* | ~11 h |
| g6.xlarge | L4 (24 GB) | 0.80 | ~1.6× | 0.6 h | 6.3 h | 6.9 h | ~$11 | ~7 h |
| **g5.xlarge** | **A10G (24 GB)** | **1.01** | **~2.2×** | **0.45 h** | **4.5 h** | **5 h** | **~$10** | **~5 h** |
| g6e.xlarge | L40S (48 GB) | 1.86 | ~3.5× | 0.3 h | 2.9 h | 3.1 h | ~$12 | ~3 h |

\* The T4 has only 16 GB, so `run_all.py` skips `e3_big_full` (the 1.5B model on full pages). On a T4 that result is missing from the paper.

Disks add about $0.30 in total, and S3 storage is a few cents.
Spot usually costs 50–70 % less. Spot instances can be interrupted, and a relaunch redoes the run that was in progress.

**Pick g5.xlarge.** All four options cost about $10–12, so the real choices are time and completeness:
- The g5's A10G has 24 GB, so the full experiment plan runs, `e3_big_full` included.
- Its memory bandwidth is twice the L4's, which speeds up the decode-heavy runs (the authors' model and the rationale run each write up to 1,280 tokens per example).
- At about the same price as the T4, all three jobs finish in about 5 h instead of 11.

g6.xlarge is the fallback if g5 capacity or quota is short. Use g6e.xlarge only if a deadline makes the ~2 h it saves worth ~$2.

## Before the first launch

1. **GPU quota.** New AWS accounts often have a quota of 0 vCPUs for G instances. Three `*.xlarge` instances at once need 12.
   `check` shows the current quota. If it is too low, request an increase in Service Quotas:
   EC2 → "Running On-Demand G and VT instances" (or "All G and VT Spot Instance Requests" for Spot).
   Approval can take from minutes to a few days, so request it early.
2. **Plan.** Free plan projects can launch these GPU instances: a dry run of g4dn, g5, g6 and g6e passed the permission check.
   Usage is paid from the plan's credits (`aws freetier get-account-plan-state` shows what's left), and all three jobs need about $5–12.
3. **Spend limit.** If your project has a spend limit, make sure it is above about $15.
