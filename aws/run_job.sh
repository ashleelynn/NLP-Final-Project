#!/usr/bin/env bash
# Runs on the GPU machine and does the work of one notebook, saving results to S3 as it goes.
#
#   bash run_job.sh <job> s3://<bucket>/<job>   on an EC2 instance: syncs to S3 itself, then shuts
#                                               the instance down (it was launched to terminate on shutdown)
#   bash run_job.sh <job> sagemaker             in a SageMaker training job: writes to /opt/ml/checkpoints,
#                                               which SageMaker copies to S3 and restores on a restart
#
# Expects the notebooks next to this script (webwm.sh launch puts them there).
# Safe to run again: results already in S3 are restored first and finished runs are skipped,
# so a replacement for an interrupted Spot instance picks up where the last one stopped.
set -uo pipefail
JOB=${1:?job: milestone, part1 or part2}
DEST=${2:?s3 destination or sagemaker}
HERE=$(cd "$(dirname "$0")" && pwd)
SM=0; WORK=/opt/webwm/work/$JOB
if [ "$DEST" = sagemaker ]; then SM=1; WORK=${WEBWM_WORK:-/opt/ml/checkpoints}; fi
mkdir -p "$WORK" && cd "$WORK" || exit 1
exec > >(tee -a "$WORK/job.log") 2>&1

say() { echo "[$(date -u +%F' '%H:%M:%S)Z] $*"; }
status() {
  if [ $SM = 1 ]; then echo "$1" > "$WORK/STATUS"; else echo "$1" | aws s3 cp - "$DEST/STATUS" --only-show-errors || true; fi
}
push() {
  [ $SM = 1 ] && return 0   # SageMaker uploads everything in the checkpoint folder by itself
  [ -d runs ] && aws s3 sync runs "$DEST/runs" --only-show-errors
  aws s3 cp "$WORK/job.log" "$DEST/job.log" --only-show-errors
}
finish() {
  code=$?
  [ -n "$SYNC_PID" ] && { pkill -P "$SYNC_PID"; kill "$SYNC_PID"; } 2>/dev/null
  if [ "$code" = 0 ]; then status "finished $(date -u +%FT%TZ)"; else status "failed (exit $code) $(date -u +%FT%TZ)"; fi
  say "job ended with exit code $code"
  push || true
  if [ $SM = 0 ] && [ "${WEBWM_NO_SHUTDOWN:-0}" != 1 ]; then say "shutting down"; shutdown -h now; fi
}

case "$JOB" in
  milestone) NB=WebWM_Colab.ipynb ;;
  part1)     NB=webwm_final_part1.ipynb ;;
  part2)     NB=webwm_final_part2.ipynb ;;
  *) echo "unknown job $JOB"; exit 2 ;;
esac

SYNC_PID=""
trap finish EXIT
status "starting $(date -u +%FT%TZ)"
say "job $JOB on $(nvidia-smi -L 2>/dev/null | head -1)"

# Python: the Deep Learning AMI ships PyTorch with CUDA in /opt/pytorch (older ones: a conda env).
if [ $SM = 1 ]; then
  :   # the SageMaker PyTorch image already has it on PATH
elif [ -f /opt/pytorch/bin/activate ]; then
  source /opt/pytorch/bin/activate
elif [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  source /opt/conda/etc/profile.d/conda.sh && conda activate pytorch
fi
python -c 'import torch, sys; ok = torch.cuda.is_available(); print("torch", torch.__version__, "cuda", ok); sys.exit(0 if ok else 1)' \
  || { say "no CUDA PyTorch found"; status "failed: no GPU"; exit 1; }
pip install -q peft transformers pandas pyarrow huggingface_hub boto3
pip uninstall -q -y torchao 2>/dev/null   # the notebooks do the same: peft refuses to load next to old torchao

# Optional Hugging Face token (avoids anonymous-download throttling), from Secrets Manager secret webwm/hf-token.
# Never printed. Without the secret, downloads stay anonymous.
HF_TOKEN=$(python - 2>/dev/null <<'EOF'
import json, os, boto3
region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-2"
s = boto3.client("secretsmanager", region_name=region).get_secret_value(SecretId="webwm/hf-token")["SecretString"].strip()
try:
    d = json.loads(s)
    s = d.get("HF_TOKEN") or next(iter(d.values()))
except ValueError:
    pass
print(s.strip())
EOF
) || HF_TOKEN=""
if [ -n "$HF_TOKEN" ]; then export HF_TOKEN; say "using the Hugging Face token from Secrets Manager"; else unset HF_TOKEN; say "no Hugging Face token found; downloading anonymously"; fi

# The notebook is the single source of truth: write out its %%writefile cells.
python - "$HERE/$NB" <<'EOF'
import json, sys
for c in json.load(open(sys.argv[1]))["cells"]:
    s = "".join(c["source"])
    if c["cell_type"] == "code" and s.startswith("%%writefile"):
        head, body = s.split("\n", 1)
        open(head.split()[1], "w").write(body)
        print("wrote", head.split()[1])
EOF

mkdir -p runs
if [ $SM = 1 ]; then
  say "$(ls runs | wc -l) earlier runs restored by SageMaker"
else
  aws s3 sync "$DEST/runs" runs --only-show-errors && say "restored $(ls runs | wc -l) earlier runs from S3"
  ( while sleep 300; do push; done ) &
  SYNC_PID=$!
fi

data() {  # the download site sometimes refuses the first request
  for wait in 0 30 60 120; do
    sleep "$wait"; python prepare_data.py "$@" && return 0
  done
  return 1
}
run_once() {  # milestone runs: skip what is already done
  local name=$1; shift
  if [ -f "runs/$name/metrics.json" ]; then say "$name already done"; return; fi
  say "starting $name"; python -u run_model.py "$@" --out "runs/$name"; push
}

status "running $(date -u +%FT%TZ)"
case "$JOB" in
  milestone)
    data || exit 1
    python baseline_nochange.py | tee runs/no_change.txt
    run_once zeroshot --mode zeroshot --eval_n 200
    run_once twoshot  --mode zeroshot --shots 2 --eval_n 200
    run_once e1_full  --mode train --context full --epochs 2 --bs 1 --accum 8
    python - <<'EOF' | tee runs/summary.txt
import glob, json
for f in sorted(glob.glob("runs/*/metrics.json")):
    m = json.load(open(f)); print(f)
    for k in ("scores", "scores_located", "scores_fallback"):
        print("  ", k, m.get(k))
EOF
    ;;
  part1) data || exit 1;          python -u run_all.py --part 1; python summarize.py ;;
  part2) data --extra || exit 1;  python -u run_all.py --part 2; python summarize.py ;;
esac
