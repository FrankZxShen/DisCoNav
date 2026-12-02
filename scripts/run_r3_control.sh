#!/usr/bin/env bash
# Discussion and allocation variants (2 robots, HM3D v0.2, 500 steps).
#
#   run_r3_control.sh <config> <seed> [extra main.py args ...]
#
# configs:
#   critique         full method (default flags)
#   none             no discussion: DS^f = DS, then voting and VCG allocation
#   self_reassess    thinker re-examines its own proposal without any critique
#   random_critique  thinker receives a critique sampled from other episodes
#   independent      every robot takes its own argmax frontier (conflicts allowed)
#   hungarian        exact one-frontier-per-robot maximum-weight assignment
#   abstention | symmetric | distance | confidence | round_robin
#                    refuter protocols (supplementary material)
#
# Environment variables (defaults in brackets):
#   DISCONAV_BASE_URL       LVLM server of THIS run [http://127.0.0.1:31559];
#                           start one server per parallel run on its own port
#   DISCONAV_OUT_ROOT       output root [./VLM_EXP/r3_controls]
#   DISCONAV_CRITIQUE_POOL  pool for random_critique [data/critique_pool.jsonl]
#   DISCONAV_TASK_CONFIG    [tasks/multi_objectnav_hm3d.yaml]
#   DISCONAV_TOTAL_SCENES   --total_num_scenes [auto]
#   DISCONAV_MAX_STEPS      --max_episode_length [500]
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

CONFIG="${1:?usage: run_r3_control.sh <config> <seed> [main.py args ...]}"
SEED="${2:?usage: run_r3_control.sh <config> <seed> [main.py args ...]}"
shift 2

DISCONAV_TASK_CONFIG="${DISCONAV_TASK_CONFIG:-tasks/multi_objectnav_hm3d.yaml}"
DISCONAV_MAX_STEPS="${DISCONAV_MAX_STEPS:-500}"
DISCONAV_TOTAL_SCENES="${DISCONAV_TOTAL_SCENES:-auto}"
DISCONAV_BASE_URL="${DISCONAV_BASE_URL:-http://127.0.0.1:31559}"
DISCONAV_OUT_ROOT="${DISCONAV_OUT_ROOT:-./VLM_EXP/r3_controls}"
DISCONAV_CRITIQUE_POOL="${DISCONAV_CRITIQUE_POOL:-data/critique_pool.jsonl}"

case "$CONFIG" in
    critique)        MODE_ARGS=() ;;
    none)            MODE_ARGS=(--discussion_mode none) ;;
    self_reassess)   MODE_ARGS=(--discussion_mode self_reassess) ;;
    random_critique) MODE_ARGS=(--discussion_mode random_critique --critique_pool "$DISCONAV_CRITIQUE_POOL") ;;
    independent)     MODE_ARGS=(--allocation independent) ;;
    hungarian)       MODE_ARGS=(--allocation hungarian) ;;
    abstention|symmetric|distance|confidence|round_robin)
                     MODE_ARGS=(--refuter_protocol "$CONFIG") ;;
    *) echo "unknown config: $CONFIG" >&2; exit 2 ;;
esac

RUN_TAG="${CONFIG}"

ARGS=(
    -d "${DISCONAV_OUT_ROOT}/${RUN_TAG}/"
    --exp_name "seed_${SEED}"
    --seed "${SEED}"
    --num_agents 2
    --visualize 2
    --print_images 1
    --num_sem_categories 16
    --task_config "${DISCONAV_TASK_CONFIG}"
    --base_url "${DISCONAV_BASE_URL}"
    -el "${DISCONAV_MAX_STEPS}"
    --total_num_scenes "${DISCONAV_TOTAL_SCENES}"
)
if [ "${#MODE_ARGS[@]}" -gt 0 ]; then
    ARGS+=("${MODE_ARGS[@]}")
fi

exec python main.py "${ARGS[@]}" "$@"
