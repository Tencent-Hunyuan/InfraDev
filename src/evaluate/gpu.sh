#!/usr/bin/env bash
# GPU discovery and selection utility
# Usage: source this file or run directly to list available GPUs
#
# Functions:
#   find_available_gpus [--count N] [--threshold PCT] [--min-memory GB]
#     --count N        Number of GPUs needed (default: 1)
#     --threshold PCT  Max memory utilization % to consider "available" (default: 10)
#     --min-memory GB  Minimum total memory in GB per GPU (default: 0)
#
# Output: comma-separated GPU indices (e.g., "0,1,3")
# Exit code: 0 if enough GPUs found, 1 otherwise

set -euo pipefail

find_available_gpus() {
    local count=1
    local threshold=10
    local min_memory=0

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --count)    count="$2"; shift 2 ;;
            --threshold) threshold="$2"; shift 2 ;;
            --min-memory) min_memory="$2"; shift 2 ;;
            *) echo "Unknown option: $1" >&2; return 1 ;;
        esac
    done

    if ! command -v nvidia-smi &>/dev/null; then
        echo "Error: nvidia-smi not found" >&2
        return 1
    fi

    local available=()

    while IFS=', ' read -r idx mem_used mem_total gpu_util; do
        # Skip empty lines
        [[ -z "$idx" ]] && continue

        # Calculate memory utilization percentage
        if (( mem_total == 0 )); then
            continue
        fi
        local mem_pct=$(( mem_used * 100 / mem_total ))
        local mem_total_gb=$(( mem_total / 1024 ))

        # Check thresholds
        if (( mem_pct < threshold )) && (( mem_total_gb >= min_memory )); then
            available+=("$idx")
        fi
    done < <(nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits 2>/dev/null)

    if (( ${#available[@]} < count )); then
        echo "Error: need $count GPU(s) but only ${#available[@]} available (threshold: ${threshold}% mem usage, min memory: ${min_memory}GB)" >&2
        return 1
    fi

    # Return the first N available GPUs
    local result=""
    for (( i=0; i<count; i++ )); do
        if [[ -n "$result" ]]; then
            result="${result},${available[$i]}"
        else
            result="${available[$i]}"
        fi
    done

    echo "$result"
}

list_gpu_status() {
    if ! command -v nvidia-smi &>/dev/null; then
        echo "Error: nvidia-smi not found" >&2
        return 1
    fi

    echo "GPU Status:"
    echo "---"
    printf "%-5s %-12s %-12s %-10s %-10s\n" "ID" "Mem Used" "Mem Total" "Mem %" "GPU Util"
    echo "---"

    while IFS=', ' read -r idx mem_used mem_total gpu_util; do
        [[ -z "$idx" ]] && continue
        local mem_pct=0
        if (( mem_total > 0 )); then
            mem_pct=$(( mem_used * 100 / mem_total ))
        fi
        printf "%-5s %-12s %-12s %-10s %-10s\n" \
            "$idx" "${mem_used}MiB" "${mem_total}MiB" "${mem_pct}%" "${gpu_util}%"
    done < <(nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits 2>/dev/null)
}

# When run directly, show GPU status and available GPUs
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    list_gpu_status
    echo ""
    echo "Available GPUs (threshold <10% mem usage):"
    if gpus=$(find_available_gpus); then
        echo "  GPU IDs: $gpus"
    else
        echo "  None available"
    fi
fi
