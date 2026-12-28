"""Wait until sglang in the test pod answers /health_generate, or its log shows a Traceback / the process died. cho_sgl.py <name> [max_s]."""
import os, sys, time, subprocess
name, mx = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1500
FB = ["python3", "/tmp/claude-1000/s/940799053573/scratchpad/m1225/fb.py", "sh"]
env = dict(os.environ, NAME="sgl-main1225-test"); t0 = time.time()
while time.time() - t0 < mx:
    cmd = ("L=/home/local/data/sgl_main1225/log_%s.txt; P=$(cat /tmp/sgl.pid); kill -0 $P 2>/dev/null && echo ALIVE || echo DEAD; "
           "curl -s -m 5 -o /dev/null -w 'HTTP%%{http_code}\\n' localhost:30000/health_generate; grep -c Traceback $L; tail -n 2 $L") % name
    try:
        out = subprocess.run(FB + [cmd], env=env, capture_output=True, text=True, timeout=120).stdout
    except Exception as e:
        out = "poll error %s" % e
    if "HTTP200" in out:
        print("READY after %ds" % (time.time() - t0)); print(out); sys.exit(0)
    if "DEAD" in out or ("\n0\n" not in out and "Traceback" in out):
        print("FAILED after %ds" % (time.time() - t0)); print(out); sys.exit(1)
    time.sleep(20)
print("TIMEOUT %ds" % mx); print(out); sys.exit(2)
