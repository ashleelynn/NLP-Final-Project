#!/usr/bin/env bash
# Runs on the GPU instance. Does the work of one notebook, saves results to S3 as it goes,
# then shuts the instance down (it was launched to terminate on shutdown).
#
#   bash run_job.sh <milestone|part1|part2> s3://<bucket>/<job>
#
# Expects the notebooks next to this script (webwm.sh launch puts them there).
# Safe to run again: results already in S3 are restored first and finished runs are skipped,
# so a replacement for an interrupted Spot instance picks up where the last one stopped.
set -uo pipefail
JOB=${1:?job: milestone, part1 or part2}
DEST=${2:?s3 destination}
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=/opt/webwm/work/$JOB
mkdir -p "$WORK" && cd "$WORK" || exit 1
exec > >(tee -a "$WORK/job.log") 2>&1

say() { echo "[$(date -u +%F' '%H:%M:%S)Z] $*"; }
status() { echo "$1" | aws s3 cp - "$DEST/STATUS" --only-show-errors || true; }
push() {
  [ -d runs ] && aws s3 sync runs "$DEST/runs" --only-show-errors
  aws s3 cp "$WORK/job.log" "$DEST/job.log" --only-show-errors
}
finish() {
  code=$?
  [ -n "$SYNC_PID" ] && { pkill -P "$SYNC_PID"; kill "$SYNC_PID"; } 2>/dev/null
  if [ "$code" = 0 ]; then status "finished $(date -u +%FT%TZ)"; else status "failed (exit $code) $(date -u +%FT%TZ)"; fi
  say "job ended with exit code $code"
  push || true
  if [ "${WEBWM_NO_SHUTDOWN:-0}" != 1 ]; then say "shutting down"; shutdown -h now; fi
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
if [ -f /opt/pytorch/bin/activate ]; then
  source /opt/pytorch/bin/activate
elif [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  source /opt/conda/etc/profile.d/conda.sh && conda activate pytorch
fi
python -c 'import torch, sys; ok = torch.cuda.is_available(); print("torch", torch.__version__, "cuda", ok); sys.exit(0 if ok else 1)' \
  || { say "no CUDA PyTorch found"; status "failed: no GPU"; exit 1; }
pip install -q peft transformers pandas pyarrow huggingface_hub
pip uninstall -q -y torchao 2>/dev/null   # the notebooks do the same: peft refuses to load next to old torchao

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
aws s3 sync "$DEST/runs" runs --only-show-errors && say "restored $(ls runs | wc -l) earlier runs from S3"
( while sleep 300; do push; done ) &
SYNC_PID=$!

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
