#!/usr/bin/env bash
# Default DisCoNav run: 2 robots, HM3D v0.2. Extra arguments are passed to main.py.
# The port matches scripts/run_vlm_server.sh.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

python main.py -d ./VLM_EXP/default/  \
    --num_agents 2 --visualize 2 \
    --print_images 1 \
    --num_sem_categories 16 \
    --task_config tasks/multi_objectnav_hm3d.yaml \
    --base_url http://127.0.0.1:31559 "$@"
