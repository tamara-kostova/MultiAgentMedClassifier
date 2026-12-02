#!/usr/bin/env bash
# Entry point of the experiments image (Dockerfile.experiments). Everything it writes goes
# to $RESULTS_DIR (default /results, mount a host directory there):
#
#   check_report.txt        Base reproduction check against the published v2 Base rows
#   outputs/eval/v2_check/  the 20-image-per-task Base rerun behind that check
#   outputs/eval/v2/        result JSONLs: <task>_abl{cnn,clip,triage,verif,sam3}.jsonl
#                           (+ <task>_base.jsonl if Base had to be rerun, see RUN_BASE)
#   outputs/results_tsv/    per-run TSV/CSV exports, all_runs_summary.tsv
#   outputs/fhir, outputs/explainability   per-image FHIR bundles and saliency maps
#   logs/                   one log per step, slot queue logs, run.log
#   summary.txt             images finished per step (500 = done)
#   CODE_VERSION, DONE      code commit of the image; DONE is written when all steps finished
#
# Resumable: start the container again with the same mount and it continues where it
# stopped (finished images are skipped).
#
# Environment (all optional):
#   GPUS="0 1"          GPU indices to use (default: all visible)
#   SLOTS_PER_GPU=2     parallel runs per GPU (default: GPU memory / 18 GB, 1..4)
#   RUN_BASE=auto       auto: rerun full Base (4 x 500 images) only if the check differs;
#                       1: always; 0: never
#   STEPS="..."         override the step list (names from server_bundle/steps.sh)
#   ABL_SKIP="ablcnn ablclip"  leave out ablations already run elsewhere (Base check still runs)
#   SKIP_CHECK=1        skip the reproduction check
#   CHECK_N=20          images per task in the check; MAX_SAMPLES=500 images per run
#   LOAD_4BIT=1         smoke tests on <15 GB GPUs only (results not comparable)
set -uo pipefail
cd /app

R="${RESULTS_DIR:-/results}"
mkdir -p "$R/logs" "$R/outputs"
ln -sfn "$R/logs" /app/logs
ln -sfn "$R/outputs" /app/outputs
cp -f /app/CODE_VERSION "$R/CODE_VERSION"
rm -f "$R/DONE"
exec > >(tee -a "$R/logs/run.log") 2>&1

export MACLF_NATIVE=1
source server_bundle/steps.sh

echo "=== experiments image start $(date -Is) on $(hostname)"
cat /app/CODE_VERSION

# Slots: one entry per parallel run, each entry a GPU index.
SLOTS=$(python docker/gpu_slots.py) || exit 1
echo "slots (one per parallel run): $SLOTS"
read -ra SLOT_ARR <<< "$SLOTS"

BASE_STEPS="base_binary_tumor base_multiclass_tumor base_ms base_stroke"

# 1. Reproduction check: Base on the first 20 images of each task, compared with the
#    published v2 Base rows. If this hardware differs, the ablation must be compared
#    with a Base rerun on the same hardware.
check_status=0
if [ "${SKIP_CHECK:-0}" != "1" ]; then
    echo "=== 1. Base reproduction check (20 images per task) $(date -Is)"
    STEP_OUT_DIR=outputs/eval/v2_check STEP_MAX_SAMPLES="${CHECK_N:-20}" SKIP_GATES=1 STEPS="$BASE_STEPS" \
        bash server_bundle/run_parallel.sh "${SLOT_ARR[@]}"
    python server_bundle/scripts/compare_base_check.py \
        --ref reference/v2 --new outputs/eval/v2_check | tee "$R/check_report.txt"
    check_status=${PIPESTATUS[0]}
fi

RUN_BASE="${RUN_BASE:-auto}"
if [ "$RUN_BASE" = "auto" ]; then
    if [ "$check_status" -ne 0 ]; then RUN_BASE=1; else RUN_BASE=0; fi
fi

# 2. The runs: full Base first if needed (the ablation is compared with it), then the
#    18 leave-one-out steps.
if [ -n "${STEPS:-}" ]; then
    RUN_STEPS="$STEPS"
else
    RUN_STEPS="${ABL_STEPS[*]}"
    # ABL_SKIP="ablcnn ablclip": leave out ablations already run elsewhere (step-name prefixes).
    for skip in ${ABL_SKIP:-}; do
        RUN_STEPS=$(tr ' ' '\n' <<< "$RUN_STEPS" | grep -v "^${skip}_" | tr '\n' ' ')
    done
    if [ "$RUN_BASE" = "1" ]; then RUN_STEPS="$BASE_STEPS $RUN_STEPS"; fi
fi
echo "=== 2. runs $(date -Is)  (rerun Base: $RUN_BASE)"
echo "steps: $RUN_STEPS"
SKIP_GATES=1 STEPS="$RUN_STEPS" bash server_bundle/run_parallel.sh "${SLOT_ARR[@]}"

# 3. Did every step finish? Each step writes one row per image; 500 = done.
echo "=== 3. summary $(date -Is)"
# shellcheck disable=SC2086
python docker/count_done.py $RUN_STEPS | tee "$R/summary.txt"
if grep -q " 500/500$" "$R/summary.txt" && ! grep -v -q " 500/500$" "$R/summary.txt"; then
    date -Is > "$R/DONE"
    echo "=== all steps finished. Send back the whole $R directory (at least outputs/eval/, logs/, check_report.txt)."
else
    echo "=== some steps are incomplete; start the container again with the same mount to resume."
fi
