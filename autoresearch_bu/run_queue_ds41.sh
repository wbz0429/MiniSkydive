#!/bin/zsh
# Sequential eval queue to avoid MaaS gateway overload (latency 2s -> 18s when 4 evals overlap).
cd /Users/steven/.gemini/antigravity/scratch/skydive-research/repos/MiniSkydive || exit 1
log() { echo "[$(date '+%H:%M:%S')] $*" >> autoresearch_bu/queue.log; }

wait_for() {  # wait until no process matches pattern
  while pgrep -f "$1" >/dev/null; do sleep 30; done
}

log "queue start; waiting for exp008"
wait_for "exp-id exp008_full111_rua_v5"
log "exp008 done -> launching exp102 (MiniSkydive RUA v5+ DeepSeek v4.1 REAL full111)"
.venv-real/bin/python autoresearch_real/eval_real.py --exp-id exp102_full111_rua_v5p_ds41 --split full111 --preset rua_v5 \
  --s1-model deepseek-v4-1-flash-1214 --s2-model deepseek-v4-1-flash-1214 --workers 3 --append-tsv --status FULL_EVAL \
  --notes "MiniSkydive RUA v5+ on DeepSeek v4.1 (S1 low / S2 high); same-model head-to-head vs exp101 official DemoAgent" \
  > autoresearch_real/exp102.log 2>&1 &
sleep 60
wait_for "exp-id exp101_full111_official_demo_ds41"
wait_for "exp-id exp102_full111_rua_v5p_ds41"
log "REAL head-to-head done -> launching BU dev20 head-to-head (both arms concurrently, same conditions, 3600s budget)"
.venv-bu/bin/python autoresearch_bu/eval_bu.py --exp-id bu101_rua_v5p_ds41_dev20 --split dev20 --preset rua_v5 \
  --s1-model deepseek-v4-1-flash-1214 --s2-model deepseek-v4-1-flash-1214 --workers 3 --max-steps 50 --task-timeout 3600 \
  --append-tsv --status DEV --notes "MiniSkydive RUA v5+ on DeepSeek v4.1; concurrent with ctrl101" > autoresearch_bu/bu101.log 2>&1 &
.venv-bu/bin/python autoresearch_bu/control_browser_use.py --exp-id ctrl101_bu0137_ds41_dev20 --split dev20 \
  --model deepseek-v4-1-flash-1214 --workers 3 --max-steps 100 --task-timeout 3600 --append-tsv \
  --notes "Official browser-use 0.13.7 default Agent + DeepSeek v4.1; concurrent with bu101" > autoresearch_bu/ctrl101.log 2>&1 &
wait
log "queue complete"
