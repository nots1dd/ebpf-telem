#!/usr/bin/env bash
# run_benchmarks.sh - run one benchmark scenario or all of them.
#
# Usage:
#   scripts/run_benchmarks.sh SCENARIO [runner args...]
#   scripts/run_benchmarks.sh --all [runner args...]
#   scripts/run_benchmarks.sh --all --quick
#   scripts/run_benchmarks.sh cpu_contention --reps 6
#
# Scenarios (see docs/METHODOLOGY.md):
#   baseline_overhead  cpu_contention  vram_pressure  cpu_inference
#   gpu_contention     thermal         mixed
#
# Presets:
#   --quick    reps 2, duration 15 s per arm (smoke pass, ~minutes)
#   --full     reps 6, scenario default durations (thermal uses 120 s arms)
#   (neither: runner defaults - reps 4, 30 s per arm, 120 s for thermal)
#
# Extra args are forwarded to benchmarks.runner (--duration, --n-predict,
# --concurrency, --output, --static-args; see docs/INTERFACES.md section 7).
# GPU-noise scenarios automatically use triton-env/bin/python for gpu_burn;
# the runner errors clearly if that venv is missing.
#
# Prerequisites: scripts/setup.sh completed (daemon, cpu_hog, llama-server,
# model), controller/ package present.
#
# Flags:
#   -h, --help    show this help.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

SCENARIOS="baseline_overhead cpu_contention cpu_inference vram_pressure gpu_contention thermal mixed"

usage() { sed -n '2,30p' "$0"; }

[ $# -ge 1 ] || { usage; exit 2; }

TARGET=""
PRESET_ARGS=()
PASSTHRU=()
while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --all) TARGET="all" ;;
        --quick) PRESET_ARGS+=(--reps 2 --duration 15) ;;
        --full) PRESET_ARGS+=(--reps 6) ;;  # scenario default durations
        baseline_overhead|cpu_contention|cpu_inference|vram_pressure|gpu_contention|thermal|mixed)
            [ -z "$TARGET" ] || { echo "error: only one scenario" >&2; exit 2; }
            TARGET="$1" ;;
        *) PASSTHRU+=("$1") ;;
    esac
    shift
done

[ -n "$TARGET" ] || { echo "error: give a scenario name or --all" >&2; usage; exit 2; }

run_one() {
    local scen="$1"
    echo
    echo "=================================================================="
    echo "  scenario: $scen   ${PRESET_ARGS[*]:-defaults} ${PASSTHRU[*]:-}"
    echo "=================================================================="
    python3 -m benchmarks.runner --scenario "$scen" \
        "${PRESET_ARGS[@]}" ${PASSTHRU[@]+"${PASSTHRU[@]}"}
}

if [ "$TARGET" = "all" ]; then
    FAILED=""
    for scen in $SCENARIOS; do
        if ! run_one "$scen"; then
            FAILED="$FAILED $scen"
            echo "WARNING: scenario $scen failed; continuing" >&2
        fi
    done
    echo
    if [ -n "$FAILED" ]; then
        echo "FAILED scenarios:$FAILED" >&2
        exit 1
    fi
else
    run_one "$TARGET"
fi

echo
echo "results written under: $REPO_ROOT/results/"
ls -1t results/*.json 2>/dev/null | head -5 | sed 's/^/  /' || true
