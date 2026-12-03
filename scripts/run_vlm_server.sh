#!/usr/bin/env bash
# Start the GLM-4V-9B OpenAI-compatible VLM server (single FastAPI worker).
# Model path, device, and port can be set on the command line.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

python SERVER/glm4v_VLM_31539.py "$@"
