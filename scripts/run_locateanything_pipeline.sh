#!/usr/bin/env bash
# Run the Gaga locateanything mask pipeline for a single scene.
#
# Supports two dataset layouts:
#   Sapien / Blender  : flat images/ folder, root transforms.json
#   PartnetVideo      : multiview_static[_start]/ subfolders, per-frame K matrix
#
# Steps mirrored from .vscode/launch.json:
#   [0] create masks      -> mask/get_raw_mask.py
#   [1] associate         -> associate.py
#   [2] lift to 3D        -> lift.py
#   [3] render + bboxes   -> render.py (--render_video --render_bboxes)
#   [4] articulate        -> articulate.py (PartnetVideo only; per-state OBBs,
#                            joint init + differentiable refine). Opt-in via
#                            --to-step 4 (default pipeline stops at step 3).
#
# Usage:
#   ./scripts/run_locateanything_pipeline.sh <scene_id> [options]
#
# Sapien examples:
#   ./scripts/run_locateanything_pipeline.sh 8961
#   ./scripts/run_locateanything_pipeline.sh 8961 --from-step 1
#   ./scripts/run_locateanything_pipeline.sh 8961 --from-step 3
#
# PartnetVideo examples:
#   DATASET_SUBDIR=partnet-video \
#   VIDEOARTGS_ROOT=/home/stone/dev/projects/articulate/VideoArtGS/outputs \
#     ./scripts/run_locateanything_pipeline.sh Table_34610
#
#   # state 0 only (multiview_static):
#   DATASET_SUBDIR=partnet-video \
#   VIDEOARTGS_ROOT=.../VideoArtGS/outputs \
#     ./scripts/run_locateanything_pipeline.sh Table_34610 --pv-state 0
#
# NOTE for PartnetVideo (step 0 prerequisite):
#   PartnetVideo joint_infos.json contains physics data, not semantic names.
#   Create data/partnet-video/<id>/classes.txt manually before running step 0.
#   Example for Table_34610 (storage table with drawers):
#     echo -e "drawer\ndrawer 2\ndrawer 3" > data/partnet-video/Table_34610/classes.txt

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GAGA_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ── Defaults (override via env vars) ─────────────────────────────────────────
DATASET_FOLDER="${DATASET_FOLDER:-${GAGA_ROOT}/data}"
DATASET_SUBDIR="${DATASET_SUBDIR:-sapien}"
IMAGE_FOLDER="${IMAGE_FOLDER:-images}"
SEG_METHOD="${SEG_METHOD:-locateanything}"
PORT="${PORT:-7860}"
OBJECT_PATH="${OBJECT_PATH:-locateanything_mask}"
RESOLUTION="${RESOLUTION:-1}"

# For sapien:    VIDEOARTGS_ROOT = .../VideoArtGS/outputs/videoartgs
#                  → init at $ROOT/sapien/<id>/init
# For partnet-video: VIDEOARTGS_ROOT = .../VideoArtGS/outputs
#                  → init at $ROOT/partnet-video/<id>/init
VIDEOARTGS_ROOT="${VIDEOARTGS_ROOT:-/home/stone/dev/projects/articulate/VideoArtGS/outputs/videoartgs}"

# PartnetVideo state: -1=both (default), 0=multiview_static, 1=multiview_static_start
PV_STATE="${PV_STATE:--1}"

VISUALIZE=1
VIS_MODE="${VIS_MODE:-bbox}"   # mask | bbox (bbox = RGB + 2D box overlay for step 0 vis)
SAVE_MULTIVIEW_BBOXES="${SAVE_MULTIVIEW_BBOXES:-1}"
RENDER_VIDEO=1
RENDER_BBOXES=1
RENDER_SKIP_ALIGN_PCA=0
RENDER_USE_DBSCAN=1
RENDER_DBSCAN_EPS=0.08
RENDER_DBSCAN_MIN_SAMPLES=20
FROM_STEP=0
TO_STEP=3

# Step 4 (articulation) defaults — override via env vars.
ART_STAGE="${ART_STAGE:-all}"               # extract | init | refine | viz | all
ART_THETA_THRESH_DEG="${ART_THETA_THRESH_DEG:-5.0}"
ART_TRANS_THRESH="${ART_TRANS_THRESH:-0.03}"
ART_REFINE_ITERS="${ART_REFINE_ITERS:-300}"
ART_LR="${ART_LR:-0.01}"
ART_LAMBDA_DEPTH="${ART_LAMBDA_DEPTH:-1.0}"
ART_REFINE_AXIS="${ART_REFINE_AXIS:-0}"
# OBB de-noising for articulation (DBSCAN largest-cluster + percentile clip).
ART_USE_DBSCAN="${ART_USE_DBSCAN:-1}"
ART_DBSCAN_EPS="${ART_DBSCAN_EPS:-0.08}"
ART_DBSCAN_MIN_SAMPLES="${ART_DBSCAN_MIN_SAMPLES:-20}"
ART_PERCENTILE="${ART_PERCENTILE:-2.0}"
ART_MAX_POINTS="${ART_MAX_POINTS:-300000}"

usage() {
    cat <<'EOF'
Usage: run_locateanything_pipeline.sh <scene_id> [options]

Positional arguments:
  scene_id              Scene id (e.g. 8961 for sapien, Table_34610 for partnet-video)

Options:
  --from-step N         First step to run: 0, 1, 2, 3, or 4 (default: 0)
  --to-step N           Last step to run: 0, 1, 2, 3, or 4 (default: 3)
                        Step 4 = articulation (PartnetVideo only; opt-in).
  --pv-state N          PartnetVideo only: -1=both states (default), 0=static, 1=start
  --no-visualize        Skip --visualize on steps 0 and 1
  --no-render-video     Step 3: skip --render_video
  --no-render-bboxes    Step 3: skip --render_bboxes
  --no-align-pca        Step 3: skip PCA-aligned OBBs (use raw AABB instead)
  -h, --help            Show this help

Environment overrides:
  GAGA_ROOT             Gaga repo root (auto-detected from script location)
  DATASET_FOLDER        Root data folder           (default: $GAGA_ROOT/data)
  DATASET_SUBDIR        Subfolder under data        (default: sapien)
  VIDEOARTGS_ROOT       VideoArtGS outputs root
      sapien:        .../VideoArtGS/outputs/videoartgs  (default)
      partnet-video: .../VideoArtGS/outputs
  IMAGE_FOLDER          Image subfolder (sapien only, default: images)
  SEG_METHOD            Segmentation method         (default: locateanything)
                        Use 'manual' for the browser-based bbox annotation UI.
                        Set PORT=7860 (or any free port) for the server.
  VIS_MODE              Step 0 vis style: bbox|mask  (default: bbox)
  SAVE_MULTIVIEW_BBOXES Step 0: write 2D bbox JSON under multiview_*/train|test/bboxes/ (default: 1)
  OBJECT_PATH           Gaga object-path name       (default: locateanything_mask)
  RESOLUTION            Camera resolution scale     (default: 1)
  PV_STATE              PartnetVideo state override (default: -1)

Paths resolved per <scene_id>:
  source_path       $DATASET_FOLDER/$DATASET_SUBDIR/<id>
  init model        $VIDEOARTGS_ROOT/$DATASET_SUBDIR/<id>/init
  lift output       $DATASET_FOLDER/$DATASET_SUBDIR/<id>/$OBJECT_PATH

PartnetVideo image naming (split+state encoded in prefix):
  multiview_static      / train/rgb → s0_tr_0000.png
  multiview_static      / test/rgb  → s0_te_0000.png
  multiview_static_start/ train/rgb → s1_tr_0000.png
  multiview_static_start/ test/rgb  → s1_te_0000.png
  This avoids stem collisions when all images are combined for training.

Step 3 outputs (under lift output):
  train/ours_*/renders, objects_pred, objects_bbox, class_bboxes.json
  video/ours_*/final_video.mp4  (unless --no-render-video)
EOF
}

die() {
    echo "error: $*" >&2
    exit 1
}

require_dir() {
    local path="$1"
    local label="$2"
    [[ -d "${path}" ]] || die "${label} not found: ${path}"
}

require_file() {
    local path="$1"
    local label="$2"
    [[ -f "${path}" ]] || die "${label} not found: ${path}"
}

SCENE_ID=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --from-step)
            FROM_STEP="${2:?--from-step requires a value}"
            shift 2
            ;;
        --to-step)
            TO_STEP="${2:?--to-step requires a value}"
            shift 2
            ;;
        --pv-state)
            PV_STATE="${2:?--pv-state requires a value}"
            shift 2
            ;;
        --no-visualize)
            VISUALIZE=0
            shift
            ;;
        --no-render-video)
            RENDER_VIDEO=0
            shift
            ;;
        --no-render-bboxes)
            RENDER_BBOXES=0
            shift
            ;;
        --no-align-pca)
            RENDER_SKIP_ALIGN_PCA=1
            shift
            ;;
        -*)
            die "unknown option: $1 (try --help)"
            ;;
        *)
            [[ -z "${SCENE_ID}" ]] || die "unexpected extra argument: $1"
            SCENE_ID="$1"
            shift
            ;;
    esac
done

[[ -n "${SCENE_ID}" ]] || { usage; die "scene_id is required"; }
[[ "${FROM_STEP}" =~ ^[0-4]$ ]] || die "--from-step must be 0, 1, 2, 3, or 4"
[[ "${TO_STEP}" =~ ^[0-4]$ ]]   || die "--to-step must be 0, 1, 2, 3, or 4"
(( FROM_STEP <= TO_STEP ))       || die "--from-step must be <= --to-step"
[[ "${PV_STATE}" =~ ^-?[0-9]+$ ]] || die "--pv-state must be an integer"

SCENE="${DATASET_SUBDIR}/${SCENE_ID}"
SOURCE_PATH="${DATASET_FOLDER}/${DATASET_SUBDIR}/${SCENE_ID}"
INIT_MODEL_PATH="${VIDEOARTGS_ROOT}/${DATASET_SUBDIR}/${SCENE_ID}/init"
OUTPUT_MODEL_PATH="${DATASET_FOLDER}/${DATASET_SUBDIR}/${SCENE_ID}/${OBJECT_PATH}"

# Detect PartnetVideo layout (multiview_static/ subfolder present)
IS_PARTNET_VIDEO=0
if [[ -d "${SOURCE_PATH}/multiview_static" ]]; then
    IS_PARTNET_VIDEO=1
fi

VIS_FLAG=()
if [[ "${VISUALIZE}" -eq 1 ]]; then
    VIS_FLAG=(--visualize --vis_mode "${VIS_MODE}")
fi

STEP0_BBOX_FLAGS=()
if [[ "${SAVE_MULTIVIEW_BBOXES}" -eq 1 ]]; then
    STEP0_BBOX_FLAGS=(--save_multiview_bboxes)
else
    STEP0_BBOX_FLAGS=(--no_save_multiview_bboxes)
fi

PV_STATE_DESC="both"
if [[ "${PV_STATE}" -eq 0 ]]; then PV_STATE_DESC="static only"; fi
if [[ "${PV_STATE}" -eq 1 ]]; then PV_STATE_DESC="start only";  fi

echo "Gaga locateanything pipeline"
echo "  scene_id:          ${SCENE_ID}"
echo "  dataset:           ${DATASET_SUBDIR}$( [[ ${IS_PARTNET_VIDEO} -eq 1 ]] && echo ' (PartnetVideo)' || echo '' )"
if [[ "${IS_PARTNET_VIDEO}" -eq 1 ]]; then
    echo "  pv_state:          ${PV_STATE} (${PV_STATE_DESC})"
fi
echo "  source_path:       ${SOURCE_PATH}"
echo "  init model:        ${INIT_MODEL_PATH}"
echo "  lift output:       ${OUTPUT_MODEL_PATH}"
echo "  steps:             ${FROM_STEP} -> ${TO_STEP}"
echo

cd "${GAGA_ROOT}"

run_step_0() {
    echo "=== [0/3] create masks ==="
    require_dir "${SOURCE_PATH}" "source_path"

    if [[ "${IS_PARTNET_VIDEO}" -eq 1 ]]; then
        # Auto-detected by get_raw_mask.py; --image arg is ignored.
        if [[ "${SEG_METHOD}" != "manual" ]]; then
            require_file "${SOURCE_PATH}/classes.txt" \
                "classes.txt (create manually for PartnetVideo — one part query per line)"
        fi

        python mask/get_raw_mask.py \
            --dataset_folder "${DATASET_FOLDER}" \
            --scene "${SCENE}" \
            --seg_method "${SEG_METHOD}" \
            --pv_state "${PV_STATE}" \
            --port "${PORT}" \
            "${VIS_FLAG[@]}" \
            "${STEP0_BBOX_FLAGS[@]}"
    else
        require_dir "${SOURCE_PATH}/${IMAGE_FOLDER}" "image folder"

        python mask/get_raw_mask.py \
            --dataset_folder "${DATASET_FOLDER}" \
            --scene "${SCENE}" \
            --image "${IMAGE_FOLDER}" \
            --seg_method "${SEG_METHOD}" \
            --port "${PORT}" \
            "${VIS_FLAG[@]}"
    fi
}

run_step_1() {
    echo "=== [1/3] associate masks ==="
    require_dir "${SOURCE_PATH}" "source_path"
    require_dir "${INIT_MODEL_PATH}" "init model_path"
    require_file "${INIT_MODEL_PATH}/cfg_args" "init cfg_args"

    local pv_flag=()
    if [[ "${IS_PARTNET_VIDEO}" -eq 1 ]]; then
        pv_flag=(--pv_state "${PV_STATE}")
    fi

    python associate.py \
        --source_path "${SOURCE_PATH}" \
        --model_path "${INIT_MODEL_PATH}" \
        --seg_method "${SEG_METHOD}" \
        --resolution "${RESOLUTION}" \
        --object_path "${OBJECT_PATH}" \
        "${pv_flag[@]}" \
        "${VIS_FLAG[@]}"
}

run_step_2() {
    echo "=== [2/3] lift masks to 3D ==="
    require_dir "${SOURCE_PATH}" "source_path"
    require_dir "${INIT_MODEL_PATH}" "trained_model_path (init)"
    require_file "${INIT_MODEL_PATH}/cfg_args" "init cfg_args"

    local pv_flag=()
    if [[ "${IS_PARTNET_VIDEO}" -eq 1 ]]; then
        pv_flag=(--pv_state "${PV_STATE}")
    fi

    python lift.py \
        --source_path "${SOURCE_PATH}" \
        --trained_model_path "${INIT_MODEL_PATH}" \
        --model_path "${OUTPUT_MODEL_PATH}" \
        --object_path "${OBJECT_PATH}" \
        --eval \
        --resolution "${RESOLUTION}" \
        "${pv_flag[@]}"
}

run_step_3() {
    echo "=== [3/3] render masks + bboxes ==="
    require_dir "${OUTPUT_MODEL_PATH}" "lift model_path"
    require_file "${OUTPUT_MODEL_PATH}/cfg_args" "lift cfg_args"
    require_file "${OUTPUT_MODEL_PATH}/info.json" "associate info.json"

    local render_flags=()
    if [[ "${RENDER_VIDEO}" -eq 1 ]]; then
        render_flags+=(--render_video)
    fi
    if [[ "${RENDER_BBOXES}" -eq 1 ]]; then
        render_flags+=(--render_bboxes)
    fi
    if [[ "${RENDER_USE_DBSCAN}" -eq 1 ]]; then
        render_flags+=(--bbox_use_dbscan)
        render_flags+=(--bbox_dbscan_eps "${RENDER_DBSCAN_EPS}")
        render_flags+=(--bbox_dbscan_min_samples "${RENDER_DBSCAN_MIN_SAMPLES}")
    fi
    if [[ "${RENDER_SKIP_ALIGN_PCA}" -eq 1 ]]; then
        render_flags+=(--bbox_skip_align_pca)
    fi

    python render.py \
        --model_path "${OUTPUT_MODEL_PATH}" \
        --object_path "${OBJECT_PATH}" \
        --resolution "${RESOLUTION}" \
        "${render_flags[@]}"
}

run_step_4() {
    echo "=== [4/4] articulation (per-state OBBs + joint init + refine) ==="
    require_dir "${OUTPUT_MODEL_PATH}" "lift model_path"
    require_file "${OUTPUT_MODEL_PATH}/cfg_args" "lift cfg_args"
    require_file "${OUTPUT_MODEL_PATH}/info.json" "associate info.json"

    if [[ "${IS_PARTNET_VIDEO}" -ne 1 ]]; then
        die "step 4 (articulation) requires the PartnetVideo two-state layout"
    fi

    local art_flags=()
    if [[ "${ART_REFINE_AXIS}" -eq 1 ]]; then
        art_flags+=(--art_refine_axis)
    fi
    if [[ "${ART_USE_DBSCAN}" -eq 1 ]]; then
        art_flags+=(--art_use_dbscan)
    else
        art_flags+=(--art_no_dbscan)
    fi
    if [[ "${RENDER_USE_DBSCAN}" -eq 1 ]]; then
        art_flags+=(--bbox_use_dbscan)
        art_flags+=(--bbox_dbscan_eps "${RENDER_DBSCAN_EPS}")
        art_flags+=(--bbox_dbscan_min_samples "${RENDER_DBSCAN_MIN_SAMPLES}")
    fi
    if [[ "${RENDER_SKIP_ALIGN_PCA}" -eq 1 ]]; then
        art_flags+=(--bbox_skip_align_pca)
    fi

    # Articulation needs BOTH states' images, so force pv_state=-1 here.
    python articulate.py \
        --model_path "${OUTPUT_MODEL_PATH}" \
        --object_path "${OBJECT_PATH}" \
        --resolution "${RESOLUTION}" \
        --pv_state -1 \
        --art_stage "${ART_STAGE}" \
        --art_states "0,1" \
        --art_target_state 1 \
        --art_theta_thresh_deg "${ART_THETA_THRESH_DEG}" \
        --art_trans_thresh "${ART_TRANS_THRESH}" \
        --art_dbscan_eps "${ART_DBSCAN_EPS}" \
        --art_dbscan_min_samples "${ART_DBSCAN_MIN_SAMPLES}" \
        --art_percentile "${ART_PERCENTILE}" \
        --art_max_points "${ART_MAX_POINTS}" \
        --art_refine_iters "${ART_REFINE_ITERS}" \
        --art_lr "${ART_LR}" \
        --art_lambda_depth "${ART_LAMBDA_DEPTH}" \
        "${art_flags[@]}"
}

for step in $(seq "${FROM_STEP}" "${TO_STEP}"); do
    case "${step}" in
        0) run_step_0 ;;
        1) run_step_1 ;;
        2) run_step_2 ;;
        3) run_step_3 ;;
        4) run_step_4 ;;
    esac
    echo
done

echo "Done. Scene ${SCENE_ID} pipeline complete (steps ${FROM_STEP}-${TO_STEP})."
