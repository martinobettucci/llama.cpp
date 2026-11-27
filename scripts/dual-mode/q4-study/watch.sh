#!/usr/bin/env bash
# Supervise the dual-head-gemma-run.service workload: one status line every PERIOD seconds (GPU utilisation mean/max over
# 10-second samples, VRAM, cgroup memory and memory.high events, CPU seconds, current step, progress), immediate lines for
# distillation dev/selection/OOM events and errors, and alerts when the GPU or the CPU stays idle.
# Usage: bash engine/scripts/dual-mode/q4-study/watch.sh [DISTILL_LOG] [PERIOD]
log=${1:-}
period=${2:-120}
unit=dual-head-gemma-run.service
cg=/sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/dualheadgemma.slice/$unit
seen=0; idle=0; prev_cpu=$(systemctl --user show $unit -p CPUUsageNSec --value); prev_high=0
while systemctl --user is-active -q $unit; do
    sum=0; max=0; n=0
    for _ in $(seq $((period / 10))); do
        u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)
        u=${u:-0}; sum=$((sum + u)); n=$((n + 1)); [ "$u" -gt "$max" ] && max=$u
        if [ -n "$log" ] && [ -e "$log" ]; then
            c=$(wc -l < "$log")
            if [ "$c" -gt "$seen" ]; then
                sed -n "$((seen + 1)),${c}p" "$log" | grep -E '"event": "(dev|selected|no_improvement|oom|mode_check)"' | cut -c1-220
                seen=$c
            fi
        fi
        systemctl --user is-active -q $unit || break
        sleep 10
    done
    vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null | head -1)
    mem=$(systemctl --user show $unit -p MemoryCurrent --value)
    cpu=$(systemctl --user show $unit -p CPUUsageNSec --value)
    high=$(awk '$1 == "high" {print $2}' "$cg/memory.events" 2>/dev/null)
    dcpu=$(( (cpu - prev_cpu) / 1000000000 )); prev_cpu=$cpu
    step=$(ps -eo args --sort=-pcpu | grep -E '(distill|reference|evaluate|gen_kl|report|convert_lora)[a-z_-]*\.py|test-dual-mode|llama-perplexity' \
           | grep -v grep | head -1 | grep -oE '[a-z_-]+\.py [a-z]*|test-dual-mode|llama-perplexity' | head -1)
    prog=""
    [ -n "$log" ] && [ -e "$log" ] && prog=$(tail -1 "$log" | grep -oE '"step": [0-9]+' | head -1)
    echo "$(date +%H:%M) gpu=${sum:+$((sum / (n > 0 ? n : 1)))}%avg/${max}%max vram=$vram mem=$((mem / 1000000))MB high_events+=$((${high:-0} - prev_high)) cpu=${dcpu}s step=[$step] ${prog}"
    prev_high=${high:-0}
    if [ "$max" -lt 5 ]; then idle=$((idle + period)); else idle=0; fi
    [ "$idle" -ge 180 ] && echo "ALERT GPU IDLE for ${idle}s"
    [ "$dcpu" -lt $((period / 20)) ] && echo "ALERT CPU nearly idle (${dcpu}s in ${period}s)"
    journalctl --user -u $unit --since "-${period}s" --no-pager 2>/dev/null | grep -E "Traceback|Error|Killed|OOM" | cut -c1-250
done
echo "SERVICE ENDED"
grep -E "Finished bash" JOURNAL.md | tail -1 | cut -c1-200
