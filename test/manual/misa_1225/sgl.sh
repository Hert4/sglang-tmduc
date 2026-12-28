#!/bin/bash
# sgl.sh start <name> | stop | tail <name>. Server on :30000, log on PVC.
D=/home/local/data/sgl_main1225
export LD_LIBRARY_PATH=/usr/local/cuda/compat:${LD_LIBRARY_PATH:-} HF_HUB_OFFLINE=1  # driver 570 + CUDA 13.4 image
case "$1" in
start) (setsid nohup bash -c "exec python3 -m sglang.launch_server $(cat $D/args_$2.txt)" > $D/log_$2.txt 2>&1 < /dev/null & echo $! > /tmp/sgl.pid); sleep 1; echo "pid $(cat /tmp/sgl.pid)";;
stop) P=$(cat /tmp/sgl.pid); kill -TERM -- -$P 2>/dev/null; for i in $(seq 60); do kill -0 $P 2>/dev/null || break; sleep 2; done; kill -KILL -- -$P 2>/dev/null; nvidia-smi --query-gpu=memory.used --format=csv,noheader;;
tail) tail -n ${3:-30} $D/log_$2.txt;;
esac
