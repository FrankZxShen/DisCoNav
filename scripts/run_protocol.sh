#!/usr/bin/env bash
# Run one discussion protocol (2 robots, HM3D v0.2). Output: VLM_EXP/protocols/<name>/.
#   random       uniformly random refuter (default, same as scripts/run_default.sh)
#   distance     refuter = frontier proposer closest to the most-proposed frontier
#   confidence   refuter = robot with the highest initial decision score
#   round_robin  refuter rotates by robot id across discussion rounds
#   symmetric    both robots critique each other, then both reassess
#   abstention   random refuter may challenge, confirm, or abstain
# Extra arguments are passed to main.py (e.g. --seed 7 --base_url http://127.0.0.1:31559).
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

PROTOCOL="${1:?usage: run_protocol.sh <random|distance|confidence|round_robin|symmetric|abstention> [main.py args ...]}"
shift

OUT="./VLM_EXP/protocols/${PROTOCOL}/"

python main.py -d "${OUT}" \
    --num_agents 2 --visualize 2 \
    --print_images 1 \
    --num_sem_categories 16 \
    --task_config tasks/multi_objectnav_hm3d.yaml \
    --base_url http://127.0.0.1:31559 \
    --refuter_protocol "${PROTOCOL}" "$@"
