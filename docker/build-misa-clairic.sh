#!/usr/bin/env bash
# BASE=<registry>/aiteam/sglang-tmduc:cu130-20261208-r2 bash docker/build-misa-clairic.sh <registry>/library-runai/sglang-tmduc:<tag>
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf clairic_sp
pip install --no-deps --target clairic_sp --python-version 3.12 --only-binary=:all: \
  --platform manylinux2014_x86_64 fla-core==0.6.0 flash-linear-attention==0.6.0 pypdfium2==5.15.2
docker buildx build --builder misa-bk --build-arg BASE="${BASE:?}" -f docker/Dockerfile.misa-clairic -t "$1" --push .
