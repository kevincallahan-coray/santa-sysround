#!/usr/bin/env bash
# Sample GPU utilization of running pods whose name matches a prefix, append to a log,
# and print each pod's rolling average over the last 3 hours (the NRP policy window).
# No sleeps: each nvidia-smi call is a back-to-back sample.
# Usage: gpu-util-check.sh <pod-name-prefix> <log-file> [samples-per-pod]
set -u
PREFIX=${1:?pod prefix}; LOG=${2:?log file}; N=${3:-5}
now=$(date +%s)
pods=$(kubectl get pods --no-headers --field-selector=status.phase=Running \
        -o custom-columns=NAME:.metadata.name,START:.status.startTime 2>/dev/null | grep "^$PREFIX")
while read -r pod start; do
  [ -z "$pod" ] && continue
  vals=$(kubectl exec "$pod" -c run -- sh -c \
    "for i in \$(seq $N); do nvidia-smi --query-gpu=name,utilization.gpu --format=csv,noheader,nounits; done" 2>/dev/null)
  [ -z "$vals" ] && { echo "WARN $pod: could not sample"; continue; }
  gpu=$(echo "$vals" | head -1 | cut -d, -f1 | sed 's/^ *//; s/NVIDIA //; s/GeForce //')
  avg=$(echo "$vals" | awk -F, '{s+=$2} END{printf "%.0f", s/NR}')
  echo "$now $pod $start ${gpu// /_} $avg" >> "$LOG"
done <<< "$pods"
# Rolling 3h average per currently-running pod.
printf "%-46s %-10s %6s %8s %5s %s\n" POD GPU AGE_MIN AVG3H_% N NOW_%
while read -r pod start; do
  [ -z "$pod" ] && continue
  st=$(date -d "$start" +%s 2>/dev/null || echo "$now")
  awk -v p="$pod" -v cut=$((now-10800)) -v now="$now" -v st="$st" '
    $2==p && $1>=cut {s+=$5; n++; g=$4; if ($1==now) cur=$5}
    END{ if(n) printf "%-46s %-10s %6d %8.0f %5d %s%s\n", p, g, (now-st)/60, s/n, n, cur,
                 (s/n<45 ? "  <-- LOW" : "") }' "$LOG"
done <<< "$pods"
