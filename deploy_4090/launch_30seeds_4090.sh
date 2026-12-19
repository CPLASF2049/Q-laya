#!/bin/bash
# Launch all 30 seeds on the single RTX 4090.
set -euo pipefail
ROOT=/root/autodl-tmp/QML-laya
mkdir -p "$ROOT/logs" /root/QML-laya-native/results/stage_b
nohup bash "$ROOT/deploy/worker_30seeds_4090.sh" 0 \
  "17,29,43,59,71,89,101,127,149,173,191,211,233,257,281,307,331,359,389,419,449,479,509,541,577,613,653,691,733,773" \
  > "$ROOT/logs/gpu0.log" 2>&1 < /dev/null &
echo $! > "$ROOT/logs/gpu0.pid"
echo "launched pid=$(cat "$ROOT/logs/gpu0.pid")"
