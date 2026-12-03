# DisCoNav

Code for *Enhancing Multi-Robot Goal-Oriented Navigation Through Multimodal
Chain-of-Thought Score Collaboration* (IEEE TPAMI).

## Setup

- Habitat-Sim and Habitat-Lab, with the multi-robot version in `multi-robot-setting/`
- detectron2
- YOLOv10 weights in `detect/yolov10m`, RedNet weights in `data/Rednetmodel/`
- GLM-4V-9B checkpoint in `LLMs/glm-4v-9b`
- HM3D v0.2 and MP3D ObjectNav data in `data/`

```bash
pip install -r requirements.txt
```

## Run

Start the LVLM server:

```bash
scripts/run_vlm_server.sh --device cuda:0
```

Run DisCoNav with two robots on HM3D v0.2:

```bash
scripts/run_default.sh --seed 7
```

Use `--num_agents` and `--task_config` for other robot numbers and datasets.
All options are listed in `arguments.py`.
