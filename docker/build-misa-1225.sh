#!/usr/bin/env bash
# Registry-side build of the main1225 image with crane: the ~17 GB base never lands on this disk.
#   bash docker/build-misa-1225.sh r1            -> 10.8.28.92/aiteam/sglang-tmduc:cu130-<yyyymmdd>-r1
#   DRY_RUN=1 bash docker/build-misa-1225.sh r1  -> only writes $WORK/layer.tar and prints the rest
# Same content as docker/Dockerfile.misa-1225, plus whiteouts for what COPY cannot delete:
# python/sglang paths removed since the base commit and the base's old flashinfer dist-info.
# The code layer is the committed HEAD (git archive), not the worktree.
# Optional extras, put into the code layer:
#   SP_ADD="extra_sp/. /path/to/stepquant flashprefill_sp.tar"  -> site-packages (dir/. = its contents,
#                                                                 dir = the dir itself, *.tar = extracted)
#   SPECPREFILL_DIR=<dir holding launch_specprefill.sh>          -> /opt/specprefill
# Needs crane (go-containerregistry) with push rights in ~/.docker/config.json; pip for the deps layer.
set -euo pipefail
cd "$(dirname "$0")/.."

REV=${1:?usage: $0 <rev, e.g. r1>}
BASE_TAG=${BASE_TAG:-nightly-dev-cu13-20261215-2e64d25d}
BASE_REV=${BASE_TAG##*-}               # upstream commit the base was built from
REG=10.8.28.92
SRC=lmsysorg/sglang:$BASE_TAG
MIRROR=$REG/library-runai/sglang:$BASE_TAG
DEST=$REG/aiteam/sglang-tmduc:cu130-$(date +%Y%m%d)-$REV
SP=opt/sglang/lib/python3.12/site-packages   # uv venv /opt/sglang in docker/Dockerfile
CUINDEX=134                                  # base built with CUDA_VERSION=13.4.1
W=${WORK:-/tmp/sglang-misa-1225}
CRANE="crane --insecure"                     # 10.8.28.92 is plain HTTP
TAR="tar --sort=name --exclude=__pycache__ --owner=0 --group=0 --numeric-owner --mode=go-w"   # reproducible

git rev-parse -q --verify "$BASE_REV^{commit}" >/dev/null || { echo "base commit $BASE_REV not in this repo" >&2; exit 1; }
git diff --quiet HEAD -- python/sglang docker/configs || echo "warning: uncommitted changes are not in the image" >&2

# ---- code layer: python/sglang + Run:AI shim + whiteouts + extras
st=$W/stage
rm -rf "$st" && mkdir -p "$st/sgl-workspace/sglang" "$st/opt/runai-shim"
git -c tar.umask=022 archive HEAD python/sglang | tar -x -p -C "$st/sgl-workspace/sglang"
git show HEAD:docker/configs/runai_sitecustomize.py > "$st/opt/runai-shim/sitecustomize.py"

ls_tree() { git -c core.quotePath=false ls-tree -r --name-only "$@" -- python/sglang; }
ls_tree -t HEAD > "$W/head.txt"
ls_tree -d HEAD > "$W/head_dirs.txt"
ls_tree "$BASE_REV" > "$W/base.txt"
grep -q '^"' "$W/head.txt" "$W/base.txt" && { echo "git quoted a path; whiteouts would be wrong" >&2; exit 1; }
# A removed file is whited out at its topmost ancestor missing from HEAD, so a deleted package goes away
# as a whole instead of lingering as an empty, importable namespace dir.
awk -v H="$W/head.txt" -v D="$W/head_dirs.txt" '
  BEGIN { while ((getline l < H) > 0) h[l] = 1; while ((getline l < D) > 0) d[l] = 1 }
  !($0 in h) { n = split($0, p, "/"); s = p[1] "/" p[2]
    for (i = 3; i <= n; i++) { s = s "/" p[i]; if (!(s in h)) { print s; next } if (!(s in d)) next } }
' "$W/base.txt" | sort -u > "$W/whiteouts.txt"
while IFS= read -r p; do
  : > "$st/sgl-workspace/sglang/$(dirname "$p")/.wh.$(basename "$p")"
done < "$W/whiteouts.txt"

if [ -n "${SP_ADD:-}" ]; then
  mkdir -p "$st/$SP"
  for x in $SP_ADD; do
    case $x in *.tar) tar -x -p -f "$x" -C "$st/$SP" ;; *) cp -a "$x" "$st/$SP/" ;; esac
  done
fi
if [ -n "${SPECPREFILL_DIR:-}" ]; then
  mkdir -p "$st/opt/specprefill" && cp -a "$SPECPREFILL_DIR/." "$st/opt/specprefill/"
fi
printf 'sglang-tmduc %s on %s\nSP_ADD=%s\nSPECPREFILL_DIR=%s\n' \
  "$(git rev-parse HEAD)" "$SRC" "${SP_ADD:-}" "${SPECPREFILL_DIR:-}" > "$st/opt/misa-image.txt"
$TAR --mtime=@"$(git log -1 --format=%ct HEAD)" -C "$st" -cf "$W/layer.tar" opt sgl-workspace
rm -rf "$st"
echo "layer.tar $(du -h "$W/layer.tar" | cut -f1): $(wc -l < "$W/head.txt") HEAD paths," \
  "$(comm -23 <(sort "$W/base.txt") <(sort "$W/head.txt") | wc -l) base files gone, $(wc -l < "$W/whiteouts.txt") whiteouts"

# ---- deps layer: pins upstream moved between the base commit and HEAD (docker/Dockerfile FLASHINFER_VERSION)
fi_ver() { sed -n 's/^ARG FLASHINFER_VERSION=//p'; }
NEW_FI=$(fi_ver < docker/Dockerfile)
OLD_FI=$(git show "$BASE_REV:docker/Dockerfile" | fi_ver)
deps_tar=
pip="${PIP:-python3 -m pip} install --no-deps --no-compile --target $W/deps/$SP --only-binary=:all:
  --python-version 3.12 --implementation cp --abi cp312 --abi abi3 --abi none --platform manylinux_2_28_x86_64"
build_deps() {
  rm -rf "$W/deps"
  $pip "flashinfer-python==$NEW_FI"
  $pip --index-url https://flashinfer.ai/whl "flashinfer-cubin==$NEW_FI"
  $pip --index-url "https://flashinfer.ai/whl/cu$CUINDEX" "flashinfer-jit-cache==$NEW_FI"
  rm -rf "$W/deps/$SP/bin"
  # Regular packages replace the base's copy whole (opaque dir); namespace dirs are left merged.
  for i in "$W/deps/$SP"/*/__init__.py; do [ -e "$i" ] && : > "$(dirname "$i")/.wh..wh..opq"; done
  for n in "flashinfer_python-$OLD_FI" "flashinfer_cubin-$OLD_FI" "flashinfer_jit_cache-$OLD_FI+cu$CUINDEX"; do
    : > "$W/deps/$SP/.wh.$n.dist-info"
  done
  grep -h '^Requires-Dist' "$W/deps/$SP"/*.dist-info/METADATA | sort -u | sed 's/^/deps (not installed, check the base has them): /' || true
  $TAR --mtime=@0 -C "$W/deps" -cf "$deps_tar.tmp" opt && mv "$deps_tar.tmp" "$deps_tar" && rm -rf "$W/deps"
}
if [ "$NEW_FI" != "$OLD_FI" ]; then deps_tar=$W/deps-flashinfer-$NEW_FI-cu$CUINDEX.tar; fi

if [ -n "${DRY_RUN:-}" ]; then
  cat <<EOF
dry run, would:
  refuse if $DEST exists
  [ -s ${deps_tar:-<none>} ] || pip --target: flashinfer-python/cubin/jit-cache==$NEW_FI (base has $OLD_FI) + opaque dirs + 3 dist-info whiteouts
  crane copy --platform linux/amd64 $SRC $MIRROR   (if missing)
  crane mutate $MIRROR -e LD_LIBRARY_PATH=/usr/local/cuda/compat:<base value> -e PYTHONPATH=/opt/runai-shim -t $REG/aiteam/sglang-tmduc:base-$BASE_TAG-<env hash>   (if missing)
  crane append -b <that> ${deps_tar:+-f $deps_tar }-f $W/layer.tar -t $DEST
EOF
  exit 0
fi

# 0 = tag exists, 1 = missing; anything else (auth, network) aborts.
exists() {
  local out
  if out=$($CRANE digest "$1" 2>&1); then return 0; fi
  case $out in *MANIFEST_UNKNOWN*|*NAME_UNKNOWN*|*NOT_FOUND*) return 1 ;; esac
  echo "crane digest $1: $out" >&2; exit 1
}
if exists "$DEST"; then echo "$DEST already exists; tags are immutable, use another rev" >&2; exit 1; fi
if [ -n "$deps_tar" ] && [ ! -s "$deps_tar" ]; then build_deps; fi
exists "$MIRROR" || $CRANE copy --platform linux/amd64 "$SRC" "$MIRROR"

# ENV lives in the config: set it once on a base tag of its own so each build pushes one tag only.
base_ld=$($CRANE config "$MIRROR" | python3 -c 'import json, sys
env = dict(e.split("=", 1) for e in json.load(sys.stdin)["config"].get("Env") or [])
print(env.get("LD_LIBRARY_PATH", ""))')
envs=(-e "LD_LIBRARY_PATH=/usr/local/cuda/compat${base_ld:+:$base_ld}" -e PYTHONPATH=/opt/runai-shim)
ENVBASE=$REG/aiteam/sglang-tmduc:base-$BASE_TAG-$(printf '%s\n' "${envs[@]}" | sha1sum | cut -c1-8)
exists "$ENVBASE" || $CRANE mutate "$MIRROR" "${envs[@]}" -t "$ENVBASE"

$CRANE append -b "$ENVBASE" ${deps_tar:+-f "$deps_tar"} -f "$W/layer.tar" -t "$DEST"
echo "$DEST@$($CRANE digest "$DEST")"
