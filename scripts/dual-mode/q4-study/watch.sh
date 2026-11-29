#!/usr/bin/env bash
# Supervise the dual-head-gemma-run.service workload: one status line every PERIOD seconds (GPU utilisation mean/max over
# 10-second samples, VRAM, cgroup memory and memory.high events, CPU seconds, current step, progress), immediate lines for
# distillation dev/selection/OOM events and errors, and alerts when the GPU or the CPU stays idle.
# Usage: bash engine/scripts/dual-mode/q4-study/watch.sh [DISTILL_LOG] [PERIOD] [OUTPUT_DIRECTORY]
log=${1:-}
period=${2:-120}
output=${3:-}
[[ $period =~ ^[0-9]+$ ]] && (( period >= 10 )) || { echo "period must be at least 10 seconds" >&2; exit 2; }
unit=dual-head-gemma-run.service
cg=/sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/dualheadgemma.slice/$unit
# Match this invocation's finish, even when the launcher command starts with env or Python.
start_record=$(grep -nE '^- .* Started .* in dual-head-gemma-run.service\.' JOURNAL.md | tail -1)
start_line=${start_record%%:*}
command=${start_record#* Started }
command=${command% in dual-head-gemma-run.service.*}
seen=0; idle=0; prev_cpu=$(systemctl --user show $unit -p CPUUsageNSec --value); prev_high=0
while systemctl --user is-active -q $unit; do
    sum=0; max=0; n=0
    for _ in $(seq $((period / 10))); do
        u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)
        [[ $u =~ ^[0-9]+$ ]] || u=0
        sum=$((sum + u)); n=$((n + 1)); [ "$u" -gt "$max" ] && max=$u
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
    if ! [[ $cpu =~ ^[0-9]+$ && $mem =~ ^[0-9]+$ ]]; then
        systemctl --user is-active -q "$unit" || break
        echo "CPU or memory accounting temporarily unavailable"
        continue
    fi
    [[ $prev_cpu =~ ^[0-9]+$ ]] || prev_cpu=$cpu
    dcpu=$(( (cpu - prev_cpu) / 1000000000 )); prev_cpu=$cpu
    step=$(ps -eo args --sort=-pcpu | grep -E '(distill|reference|evaluate|gen_kl|report|convert_lora)[a-z_-]*\.py|test-dual-mode|llama-perplexity' \
           | grep -v grep | head -1 | grep -oE '[a-z_-]+\.py [a-z]*|test-dual-mode|llama-perplexity' | head -1)
    prog=""
    [ -n "$log" ] && [ -e "$log" ] && prog=$(tail -1 "$log" | grep -oE '"step": [0-9]+' | head -1)
    if [[ -n $output && -d $output ]]; then
        latest=$(find "$output" -type f \( -name '*.jsonl' -o -name '*.log' -o -name '*.gguf.part' \) -printf '%T@ %p\n' | sort -nr | head -1)
        latest=${latest#* }
        if [[ -n $latest && -f $latest ]]; then
            prog="$prog file=$latest bytes=$(stat -c %s "$latest")"
        fi
    fi
    echo "$(date +%H:%M) gpu=${sum:+$((sum / (n > 0 ? n : 1)))}%avg/${max}%max vram=$vram mem=$((mem / 1000000))MB high_events+=$((${high:-0} - prev_high)) cpu=${dcpu}s step=[$step] ${prog}"
    prev_high=${high:-0}
    if [ "$max" -lt 5 ]; then idle=$((idle + period)); else idle=0; fi
    [ "$idle" -ge 180 ] && echo "ALERT GPU IDLE for ${idle}s"
    [ "$dcpu" -lt $((period / 20)) ] && echo "ALERT CPU nearly idle (${dcpu}s in ${period}s)"
    journalctl --user -u $unit --since "-${period}s" --no-pager 2>/dev/null | grep -E "Traceback|Error|Killed|OOM" | cut -c1-250
done
echo "SERVICE ENDED"
finish=$(tail -n "+${start_line:-1}" JOURNAL.md | grep -F "Finished $command with exit " | tail -1)
if [[ -n $finish ]]; then
    echo "$finish"
else
    echo "No matching launcher finish for this invocation. Check service logs for interruption."
fi
