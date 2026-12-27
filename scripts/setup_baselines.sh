#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python thirdparty/install.py

docker build -f thirdparty/4dcodebench/harness/base/Dockerfile \
  -t 4dcb/sim-base:dev thirdparty/4dcodebench
docker build -f thirdparty/4dcodebench/harness/agent/Dockerfile \
  -t omni4d/agent:4dcodebench thirdparty/4dcodebench
docker build -f thirdparty/4dcodebench/harness/scorer/Dockerfile \
  -t omni4d/scorer:4dcodebench thirdparty/4dcodebench
