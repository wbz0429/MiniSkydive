#!/bin/zsh
# Strictly sequential 4-stage DeepSeek v4.1 head-to-head evaluation queue.
# Runs ONE benchmark arm at a time (workers=3 for BU live-web, workers=4 for REAL webclones)
# so MaaS never hits 6-worker HTTP 503 contention (~1.8-2.5s/step effective throughput).
set -u
cd /Users/steven/.gemini/antigravity/scratch/skydive-research/repos/MiniSkydive || exit 1
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a autoresearch_bu/queue.log; }

: > autoresearch_bu/queue.log
log "=== Stage 1/4: BU Bench V1 dev20 — MiniSkydive RUA v5+ (deepseek-v4-1-flash-1214) ==="
.venv-bu/bin/python autoresearch_bu/eval_bu.py \
  --exp-id bu101_rua_v5p_ds41_dev20 \
  --split dev20 \
  --preset rua_v5 \
  --s1-model deepseek-v4-1-flash-1214 \
  --s1-effort low \
  --s2-model deepseek-v4-1-flash-1214 \
  --s2-effort high \
  --workers 3 \
  --max-steps 50 \
  --task-timeout 1800 \
  --append-tsv \
  --status HEAD2HEAD_OURS \
  --notes "MiniSkydive RUA v5+ (12K token budget) on DeepSeek v4.1; sequential no-contention run" \
  > autoresearch_bu/bu101.log 2>&1
log "Stage 1/4 finished (exit=$?)"

log "=== Stage 2/4: BU Bench V1 dev20 — Official browser-use 0.13.7 Harness (deepseek-v4-1-flash-1214) ==="
.venv-bu/bin/python autoresearch_bu/control_browser_use.py \
  --exp-id ctrl101_bu0137_ds41_dev20 \
  --split dev20 \
  --model deepseek-v4-1-flash-1214 \
  --workers 3 \
  --max-steps 80 \
  --task-timeout 1800 \
  --append-tsv \
  --notes "Official browser-use 0.13.7 default Agent (16K token budget) + DeepSeek v4.1; same env & judge as bu101" \
  > autoresearch_bu/ctrl101.log 2>&1
log "Stage 2/4 finished (exit=$?)"

log "=== Stage 3/4: REAL Bench v2 full111 — MiniSkydive RUA v5+ (deepseek-v4-1-flash-1214) ==="
.venv-real/bin/python autoresearch_real/eval_real.py \
  --exp-id exp102_full111_rua_v5p_ds41 \
  --split full111 \
  --preset rua_v5 \
  --s1-model deepseek-v4-1-flash-1214 \
  --s1-effort low \
  --s2-model deepseek-v4-1-flash-1214 \
  --s2-effort high \
  --workers 4 \
  --boot-retries 2 \
  --append-tsv \
  --status HEAD2HEAD_OURS \
  --notes "MiniSkydive RUA v5+ (12K token budget + /finish retry) on DeepSeek v4.1" \
  > autoresearch_real/exp102.log 2>&1
log "Stage 3/4 finished (exit=$?)"

log "=== Stage 4/4: REAL Bench v2 full111 — Official agisdk DemoAgent Harness (deepseek-v4-1-flash-1214) ==="
.venv-real/bin/python autoresearch_real/eval_real.py \
  --exp-id exp101_full111_official_demo_ds41 \
  --split full111 \
  --official-demo-model deepseek-v4-1-flash-1214 \
  --workers 4 \
  --boot-retries 2 \
  --append-tsv \
  --status OFFICIAL_BASELINE \
  --notes "Official agisdk REAL DemoAgent (12K token budget + /finish retry) on DeepSeek v4.1" \
  > autoresearch_real/exp101.log 2>&1
log "Stage 4/4 finished (exit=$?)"
log "=== ALL 4 STAGES COMPLETE ==="
