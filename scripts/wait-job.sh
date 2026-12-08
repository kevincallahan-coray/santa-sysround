#!/usr/bin/env bash
# Block until a Job is Complete or Failed (whichever comes first), then print
# its final status.  Two `kubectl wait` calls race; no sleep, no polling loop.
# Usage: scripts/wait-job.sh <job-name> [timeout, default 24h]
set -u
JOB=$1
TIMEOUT=${2:-24h}
kubectl wait --for=condition=complete "job/$JOB" --timeout="$TIMEOUT" >/dev/null 2>&1 &
A=$!
kubectl wait --for=condition=failed "job/$JOB" --timeout="$TIMEOUT" >/dev/null 2>&1 &
B=$!
wait -n "$A" "$B"
kill "$A" "$B" 2>/dev/null
wait 2>/dev/null
kubectl get job "$JOB" -o jsonpath='{.metadata.name} complete={.status.succeeded}/{.spec.completions} failed={.status.failed} conditions={range .status.conditions[*]}{.type}={.status} {end}{"\n"}'
