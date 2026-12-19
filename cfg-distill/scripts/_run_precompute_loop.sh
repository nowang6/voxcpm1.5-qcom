#!/bin/bash
# Loops precompute_dit_conditions.py until __done__ flag is set in LMDB.
# Safe to restart: each invocation of the python script resumes from the
# highest committed block (no re-computation of already-written data).
# lint: no-set-e —— 重试循环：子进程失败（如 OOM）须记录 rc 后继续循环，不能让 set -e 终止包装器
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source .venv/bin/activate
export PYTHONPATH=. CUDA_VISIBLE_DEVICES=0

OUT=/data/datasets/cfg-distill/voxcpm1.5/lmdb-v2-full
MANIFEST=/data/datasets/cfg-distill/voxcpm1.5/processed-full-44k/manifests/train.jsonl
LOG=/tmp/precompute_full.log

check_done() {
    python - <<'PY' 2>/dev/null
import lmdb, sys
try:
    env = lmdb.open(f'{__import__("os").environ["OUT"]}/part_00',
                    readonly=True, lock=False, max_dbs=1)
    sys.stdout.write('1' if env.begin().get(b'__done__') else '0')
    env.close()
except Exception:
    sys.stdout.write('0')
PY
}

while true; do
    OUT="$OUT" check_done > /tmp/_done_flag
    if [ "$(cat /tmp/_done_flag)" = "1" ]; then
        echo "[$(date)] __done__ flag present, exiting wrapper" | tee -a "$LOG"
        exit 0
    fi
    echo "[$(date)] starting precompute attempt..." | tee -a "$LOG"
    python scripts/precompute_dit_conditions.py \
        --pretrained_path "${VOXCPM_MODEL_DIR:-/data/models/VoxCPM1.5}" \
        --manifest "$MANIFEST" \
        --out_dir "$OUT" \
        --batch_size 8 --num_workers 8 >> "$LOG" 2>&1
    rc=$?
    echo "[$(date)] precompute exited rc=$rc" | tee -a "$LOG"
    # exit code 0 only when the python script completes (sets __done__). Any non-zero is OOM/kill; loop.
    if [ "$rc" -ne 0 ]; then
        sleep 30
    else
        # rc==0 could be either done or OOM; re-check
        OUT="$OUT" check_done > /tmp/_done_flag
        if [ "$(cat /tmp/_done_flag)" = "1" ]; then
            echo "[$(date)] completed" | tee -a "$LOG"
            exit 0
        fi
        echo "[$(date)] rc=0 but __done__ not set (OOM?), will retry" | tee -a "$LOG"
        sleep 30
    fi
done