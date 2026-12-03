#!/usr/bin/env bash
# Grid over the fusion weight consensus_lambda (voting_alpha fixed at 0.7) and
# the voting weight voting_alpha (consensus_lambda fixed at 0.3). 2 robots, HM3D v0.2.
# Extra arguments are passed to main.py (e.g. --seed 7 --base_url http://127.0.0.1:31559).
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

run() {
    python main.py -d "./VLM_EXP/consensus_grid/lambda_${1}_alpha_${2}/" \
        --num_agents 2 --visualize 2 \
        --print_images 1 \
        --num_sem_categories 16 \
        --task_config tasks/multi_objectnav_hm3d.yaml \
        --base_url http://127.0.0.1:31559 \
        --consensus_lambda "$1" --voting_alpha "$2" "${@:3}"
}

for lambda in 0.3 0.5 0.7 0.9; do run "$lambda" 0.7 "$@"; done
for alpha in 0.3 0.5 0.9; do run 0.3 "$alpha" "$@"; done
