"""Call a filebox-style pod: fb.py sh '<cmd>' | up <local> <pod_path>. NAME, PROJECT env. Token read from ~/.<name>_token, else from the live workload env (PHASE0_TOKEN), never printed."""
import json, os, ssl, sys, urllib.request
NAME = os.environ.get("NAME", "filebox-rsacp"); PROJECT = os.environ.get("PROJECT", "rs-ai-core-platform")
TF = os.path.expanduser("~/." + NAME.replace("-", "_") + "_token")
if not os.path.exists(TF):
    sys.path.insert(0, "/home/misa/CUA/MISA.ModelConfig"); os.chdir("/home/misa/CUA/MISA.ModelConfig")
    from tools.lib import get_client
    c = get_client()
    W = [w for w in c._request("GET", "/api/v1/workloads?limit=500")["workloads"] if w["name"] == NAME and w["projectName"] == PROJECT]
    sp = c._request("GET", "/api/v1/workloads/inferences/%s" % W[0]["id"])["spec"]
    tok = next(e["value"] for e in sp["environmentVariables"] if e["name"] == "PHASE0_TOKEN")
    open(TF, "w").write(tok); os.chmod(TF, 0o600)
TOK = open(TF).read().strip(); CTX = ssl._create_unverified_context()
BASE = "https://runai.misaonline.vpnlocal/%s/%s" % (PROJECT, NAME)
def call(method, path, data=None):
    r = urllib.request.Request(BASE + path, data=data, method=method, headers={"X-Token": TOK})
    with urllib.request.urlopen(r, context=CTX, timeout=590) as x: return json.loads(x.read())
if __name__ == "__main__":
    if sys.argv[1] == "sh":
        o = call("POST", "/sh", sys.argv[2].encode()); print(o.get("out", ""), o.get("err", ""), "rc=%s" % o.get("rc"), sep="\n")
    elif sys.argv[1] == "up":
        # ingress caps the body (413 near 100 MB) and this filebox ignores offset: send 64 MB part files, cat them in the pod
        dst, n = sys.argv[3], 0
        with open(sys.argv[2], "rb") as f:
            while True:
                b = f.read(64 << 20)
                if not b: break
                call("PUT", "/up?path=%s.part%03d" % (dst, n), b); n += 1
        q = " ".join("'%s.part%03d'" % (dst, i) for i in range(n))
        o = call("POST", "/sh", ("cat %s > '%s' && rm -f %s && sha256sum '%s' && stat -c %%s '%s'" % (q, dst, q, dst, dst)).encode())
        print(o.get("out"), o.get("err"), "rc=%s" % o.get("rc"))
