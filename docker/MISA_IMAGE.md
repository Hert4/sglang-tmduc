# sglang-tmduc image (main1225)

Base `lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d` (CUDA 13.4.1, torch 2.15.0, venv `/opt/sglang`,
site-packages `/opt/sglang/lib/python3.12/site-packages`, sglang editable at `/sgl-workspace/sglang/python/sglang`).

```bash
# registry-side, no docker, base never on this disk (needs crane + pip)
DRY_RUN=1 bash docker/build-misa-1225.sh r1        # layer.tar only: ~119 MB, 191 whiteouts at 44be21c379
bash docker/build-misa-1225.sh r1                  # -> 10.8.28.92/aiteam/sglang-tmduc:cu130-<yyyymmdd>-r1, prints digest
SP_ADD="extra_sp/. /path/stepquant flashprefill_sp.tar" SPECPREFILL_DIR=/path/sp bash docker/build-misa-1225.sh r2

# docker (BuildKit), same content minus whiteouts
docker buildx build -f docker/Dockerfile.misa-1225 -t <img> --push .
docker buildx build -f docker/Dockerfile.misa-1225 --build-context stepquant=/path/stepquant \
  --build-context extra_sp=extra_sp --target smoke --build-arg SMOKE="sglang stepquant fla flash_qla" .
```

## Out-of-tree layers

| Component | Source | Dockerfile.misa-1225 | build-misa-1225.sh | Enable at runtime |
|---|---|---|---|---|
| flashinfer-python/cubin/jit-cache 0.7.8 | PyPI, flashinfer.ai/whl, flashinfer.ai/whl/cu134 | `deps` stage, always | deps.tar when `docker/Dockerfile` FLASHINFER_VERSION != base's; replaces 0.7.7 dirs + dist-info | automatic (engine asserts >= 0.7.8 for flashinfer backends) |
| runai shim | `docker/configs/runai_sitecustomize.py` | always, `/opt/runai-shim` | always | `RUNAI_PATH_PREFIX`; keep `/opt/runai-shim` first if you set PYTHONPATH |
| flashprefill (+ `_C`, `flash_block_sparse_index_triton`) | rebuild `/home/misa/CUA/FlashPrefillv2` @0f8e791 `install_ops.sh` for torch 2.15.0 / py3.12 / CUDA 13.4 (old tar lost) | `--build-context flashprefill=<extracted tar>` | `SP_ADD=flashprefill_sp.tar` | `--attention-backend flashprefill` + `--flashprefill-*` |
| stepquant | `misa-services/stepquant-build/src/stepquant` (pure Python, copy the dir only: no entry point) | `--build-context stepquant=<dir>` | `SP_ADD=<dir>` | env `STEPQUANT_PLAN`, `STEPQUANT_STATE_FORMAT` (+ `STEPQUANT_HOT_FRACTION`, `_ASYNC_WRITEBACK`, `_WRITEBACK_*`) |
| flash_qla 0.1.4 | PVC paicp `/home/local/data/specprefill/py/flash_qla` | into `extra_sp` dir | `SP_ADD=extra_sp/.` | `--linear-attn-backend flashqla` (or `-prefill-`/`-decode-`) |
| fla-core 0.6.0, flash-linear-attention 0.6.0, pypdfium2 5.15.2 | `pip install --no-deps --target extra_sp --python-version 3.12 --only-binary=:all: --platform manylinux2014_x86_64 ...` (as build-misa-clairic.sh) | into `extra_sp` dir | `SP_ADD=extra_sp/.` | imported by HF-side GDN code and clairic_systemone (not on this branch) |
| specprefill launcher | PVC copy of `launch_specprefill.sh` (newer than llmops: draft `--context-length 524288`) | `--build-context specprefill=<dir>` | `SPECPREFILL_DIR=<dir>` | `bash /opt/specprefill/launch_specprefill.sh` + `SPECPREFILL_*`; not for new serving |
| flash_kda | MoonshotAI FlashKDA, CUTLASS build `FLASH_KDA_CUDA_ARCHS=90a` | not baked | not baked | `--linear-attn-backend flashkda` fails without it; rebuild for torch 2.15 first |
| duplexjev_sgl, duplexjev_sgl_proc | PVC rs `/home/local/data/sophon/sgl_dj` | not baked | not baked | `PYTHONPATH=/opt/runai-shim:/home/local/data/sophon/sgl_dj SGLANG_EXTERNAL_MODEL_PACKAGE=duplexjev_sgl SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE=duplexjev_sgl_proc SGLANG_EXTERNAL_MM_MODEL_ARCH=DuplexJevForConditionalGeneration --trust-remote-code` |
| fish_sgl_model, fish_sgl_proc | PVC rs `fish_vi/fish_sgl` | not baked | not baked | `PYTHONPATH=/opt/runai-shim:<dir> SGLANG_EXTERNAL_MODEL_PACKAGE=fish_sgl_model SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE=fish_sgl_proc FISH_MODEL_DIR=...` |
| strands_sgl | PVC rs `/home/local/data/strands-train/sgl` | not baked | not baked | `PYTHONPATH=/opt/runai-shim:/home/local/data/strands-train/sgl SGLANG_EXTERNAL_MODEL_PACKAGE=strands_sgl` |

## In-tree (python/sglang, in every build)

| Component | Enable at runtime |
|---|---|
| compactattn | `--attention-backend compactattn` + `--compactattn-*` |
| mamba tail replay | `--enable-mamba-tail-replay` [`--mamba-tail-replay-ratio`, `--mamba-tail-replay-min-tokens`] |
| int8 mamba checkpoint + DASC | `--enable-int8-mamba-checkpoint` [`--int8-mamba-ckpt-size`] `--dasc-wmax W` |
| Jev | `--enable-jev`; env `JEV_*` (`JEV_ENGINE=1` scheduler fork is a no-op since v0.5.23, `JEV_MIS` default 1) |
| probe guard | `--probe-guard-heads a.npz,b.npz` [`--probe-guard-default`] + `--enable-return-hidden-states` |
| admission control | env `SGLANG_ADMISSION_MODE=off\|shadow\|enforce` + `SGLANG_ADMISSION_*` |
| specprefill target hook | env `SPECPREFILL_DRAFT_URL` (+ `SPECPREFILL_*`), normally set by the launcher |
| layersplit decode | env `SGLANG_LAYERSPLIT_DECODE=1` [`SGLANG_LAYERSPLIT_FA=3\|4`] |
| Gemma4 noncausal | env `SGL_NONCAUSAL=1` + `--disable-radix-cache --chunked-prefill-size -1` |
| Triton split-KV verify | env `SGLANG_ENABLE_SPLITKV_VERIFY` (tmduc default on) |
| Gemma4 tool grammar | `--tool-call-parser gemma4` |
| GLM stray `</think>` fix | `--reasoning-parser glm45` |
| stream abort returns real HTTP status | always |
| cu129 CLI aliases (`--cuda-graph-max-bs`, ...) | always |

## Not refreshed by the overlay (still the base's 2e64d25d build)

| Item | Gap to HEAD | Impact |
|---|---|---|
| Rust extensions `.so` in the package dir (radix tree core, `_server`, `_multimodal`, `_bench`) | `rust/` changed in 133 files; e.g. radix-tree fixes 5b979b0014, eb24774cc0 | Python adapter of the default Rust TreeCore (`SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=rust`) is unchanged, so it should load, but those Rust fixes are absent (`=python` avoids it). `SGLANG_RUST_SERVER` (off by default) Python side changed |
| mscclpp | v0.10.1, HEAD wants v0.10.4 | only MSCCL++ MoE EP (#41565) |
| hpc-ops | older commit | only `hpc_ops` backends |
| foundry-core | not installed (extra `foundry` is not in `[all]`) | only `--cuda-graph-persistence` |
| CUDA | 13.4.1 (1208 base was 13.0.3) | compat libs on driver 570 not proven yet: GPU gate |
