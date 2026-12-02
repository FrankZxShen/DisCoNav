#!/usr/bin/env bash
# Start the GLM-4V-9B OpenAI-compatible VLM server (single FastAPI worker).
# Defaults reproduce the server configuration used for Tables 7-9:
#   model path, device, and port can be overridden on the command line.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

python SERVER/glm4v_VLM_31539.py "$@"
