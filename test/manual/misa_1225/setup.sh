#!/bin/bash
# Overlay tmduc-main1225 python/sglang onto the image tree (keeps built .so), install flashinfer 0.7.8. Idempotent per pod.
set -euo pipefail
D=/home/local/data/sgl_main1225; T=/sgl-workspace/sglang/python
[ -f /tmp/.m1225_done ] && { echo "already $(cat /tmp/.m1225_done)"; exit 0; }
rm -rf /tmp/m1225 && tar xzf $D/m1225_py.tgz -C /tmp
cp -a /tmp/m1225/python/sglang/. $T/sglang/
while read -r f; do [ -n "$f" ] && rm -rf "$T/$f"; done < $D/deleted.txt
if command -v uv >/dev/null; then uv pip install -q --python "$(command -v python3)" --no-deps $D/wheels/*.whl; else python3 -m pip install -q --no-deps $D/wheels/*.whl; fi
cat $D/HEAD.txt > /tmp/.m1225_done
python3 -c "import sglang, flashinfer, importlib.metadata as m; print('sglang', sglang.__file__, '| flashinfer', m.version('flashinfer_python'), '| cubin', m.version('flashinfer_cubin'))"
