# DisCoNav

Code for *Enhancing Multi-Robot Goal-Oriented Navigation Through Multimodal
Chain-of-Thought Score Collaboration* (IEEE TPAMI).

## Setup

- Habitat-Sim and Habitat-Lab with the multi-robot setting in `multi-robot-setting/`.
- detectron2; YOLOv10 (source in `detect/ultralytics/`, weights in `detect/yolov10m`);
  RedNet weights (`data/Rednetmodel/`).
- ObjectNav data for HM3D v0.2 and MP3D under `data/`.
- LVLM: GLM-4V-9B checkpoint.

Hardware used: one server with four NVIDIA A100 (40 GB) GPUs.

## LVLM server

```bash
scripts/run_vlm_server.sh --device cuda:<k> --port <p>
```

The server loads GLM-4V-9B in 4-bit precision (`bitsandbytes`) and runs one
FastAPI worker. All robots of a run send requests to this server. Give each
parallel run its own server and port, and pass `--base_url http://127.0.0.1:<p>`
to `main.py`.

## Running

| Experiment | Command |
|---|---|
| 2 robots, HM3D v0.2 | `scripts/run_default.sh --seed <s> --base_url http://127.0.0.1:<p>` |
| MP3D | `scripts/run_default.sh --task_config tasks/multi_objectnav_mp3d.yaml ...` |
| 1, 3 or 4 robots | `scripts/run_default.sh --num_agents <n> --task_config tasks/multi_objectnav_hm3d_<1agent\|3agents\|4agents>.yaml ...` |
| Exploration & backtracking weights and β (Fig. 8) | `scripts/run_fig8_exploration_grid.sh` |
| Fusion weight λ and voting weight α (Fig. 11) | `scripts/run_fig11_lambda_alpha.sh` |
| Discussion protocols | `scripts/run_protocol.sh <random\|distance\|confidence\|round_robin\|symmetric\|abstention> --seed <s>` |
| Discussion and allocation variants | `scripts/run_r3_control.sh <critique\|none\|self_reassess\|random_critique\|independent\|hungarian> <seed>` |

`random_critique` samples critiques from a pool built from a `critique` run:
`python scripts/build_critique_pool.py <output.log> -o data/critique_pool.jsonl`.

Main options (`arguments.py`, defaults in brackets): `--tau_es` [2], `--tau_js`
[1], `--exploration_beta` [0.3], `--consensus_lambda` [0.3], `--voting_alpha`
[0.7], `--auction_beta` [0.8], `--num_local_steps` [25], `--max_episode_length`
[500], `--refuter_protocol` [random], `--discussion_mode` [critique],
`--allocation` [vcg].

## Output

Each episode logs cumulative `multi_MR_SR` and `multi_MR_SPL`, the
single-episode `episode_MR_SPL`, and `Time:` (wall-clock time since run start).
The per-episode time `T` is `Time` divided by finished episodes.

MR-SPL is `S * L_ref / max(L_ref, mean(P_j))`. After reset,
`L_ref` is the minimum initial Habitat navmesh geodesic distance over all
robots to the configured `DISTANCE_TO` targets (`VIEW_POINTS` in the HM3D
configuration). Each `P_j` accumulates actual 3D simulator-position changes
in metres after every environment step, including the terminal step. All
robots contribute to the mean, including robots that do not reach a goal.
Efficiency is 1 when both reference and mean actual length are zero. An
unreachable robot's reference is recorded as JSON null. Evaluation requires
goal targets and at least one finite reference distance.

Success requires the same robot to issue STOP and have geodesic goal distance
at most `TASK.SUCCESS.SUCCESS_DISTANCE` (0.2 m). Each `EpisodeResult` records
the goal type and threshold, initial/final simulator positions, per-robot
optimal and actual lengths, final goal distances, STOP actions, and the
resulting success and MR-SPL.

`scripts/summarize_r3_logs.py <output.log>` summarizes one run.
`scripts/aggregate_r3.py <logs...>` recomputes SR and MR-SPL from the recorded
fields and reports mean ± std over seeds on the episodes common to every run.
