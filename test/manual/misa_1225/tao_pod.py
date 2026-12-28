"""Create sgl-main1225-test (rs-ai-core-platform, 1 GPU): image 22.12.26 + filebox server (/sh, /exec, PUT /up).
PVC/project/tolerations from template MAU. Prints the spec without secrets; --that to create. No delete of anything."""
import json, os, re, secrets, sys
sys.path.insert(0, "/home/misa/CUA/MISA.ModelConfig"); os.chdir("/home/misa/CUA/MISA.ModelConfig")
from tools.lib import get_client
NAME, PROJECT, PID = "sgl-main1225-test", "rs-ai-core-platform", "4500041"
IMAGE = "172.16.181.70/aiteam/lmsysorg/sglang:22.12.26"
c = get_client()
W = [w for w in c._request("GET", "/api/v1/workloads?limit=500")["workloads"] if w["projectName"] == PROJECT]
assert not any(w["name"] == NAME for w in W), "name already exists"
if os.environ.get("RES_FROM"):  # template from a saved spec (the live one may be gone)
    mau = json.load(open(os.environ["RES_FROM"])); sp = mau["spec"]
else:
    mau = next(w for w in W if w["name"] == os.environ.get("MAU", "jev-bench-api"))
    sp = c._request("GET", "/api/v1/workloads/inferences/%s" % mau["id"])["spec"]
keep = json.load(open("/home/misa/CUA/misa-services/jev-build/nhanh/prod_filter_r7.json"))["payload"]["spec"]
fb = json.load(open("/home/misa/CUA/misa-services/llmops/decision-env/backup/filebox-20261008-1013.json")); fb = fb[0] if isinstance(fb, list) else fb
spec = {k: v for k, v in sp.items() if k in keep and v is not None}
spec.pop("autoscaling", None)
spec.update(image=IMAGE, command=fb["spec"]["command"], args=fb["spec"]["args"],
            compute={"cpuCoreRequest": 8, "cpuMemoryRequest": "64G", "gpuDevicesRequest": 1, "largeShmRequest": True},
            priorityClass=os.environ.get("PRIO", "medium"))  # rs quota full: preemptible over quota
if os.environ.get("GPU_PORTION"):  # no whole card free: a portion of one card
    g = float(os.environ["GPU_PORTION"])
    spec["compute"] = {"cpuCoreRequest": 8, "cpuMemoryRequest": "64G", "gpuDevicesRequest": 1, "gpuRequestType": "portion", "gpuPortionRequest": g, "gpuPortionLimit": g, "largeShmRequest": True}
if os.environ.get("RES_FROM"):  # same resources as a backed-up workload spec
    src = json.load(open(os.environ["RES_FROM"]))["spec"]
    for k in ("compute", "priorityClass", "autoscaling", "nodePools", "tolerations"):
        spec[k] = src[k]
tok = secrets.token_hex(16)
spec["environmentVariables"] = [{"name": k, "value": v} for k, v in {
    "RUNAI_PATH_PREFIX": "/%s/%s" % (PROJECT, NAME), "PHASE0_TOKEN": tok, "HF_HUB_OFFLINE": "1",
    "SGLANG_DG_CACHE_DIR": "/home/local/data/.cache/m1225/deep_gemm", "TILELANG_CACHE_DIR": "/home/local/data/.cache/m1225/tilelang"}.items()]
show = json.loads(json.dumps(spec)); show["args"] = show["args"][:40] + "..."
for e in show["environmentVariables"]:
    if e["name"] == "PHASE0_TOKEN": e["value"] = "***"
print(json.dumps(show, ensure_ascii=False)[:2500])
if "--that" in sys.argv:
    tf = os.path.expanduser("~/." + NAME.replace("-", "_") + "_token"); open(tf, "w").write(tok); os.chmod(tf, 0o600)
    r = c.create_inference({"clusterId": mau["clusterId"], "projectId": PID, "name": NAME, "spec": spec})
    print("TAO", r.get("name"), r.get("actualPhase") or r.get("phase"), r.get("workloadId"))
