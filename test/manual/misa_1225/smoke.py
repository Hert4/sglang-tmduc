"""GPU smoke for tmduc-main1225, run inside the test pod: python3 smoke.py [base_url] [tool_parser].
Each check prints PASS/FAIL with the evidence; the last line counts them."""
import json, sys, time, urllib.error, urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:30000"
res = []


def post(path, body, stream=False, timeout=300):
    r = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        x = urllib.request.urlopen(r, timeout=timeout)
        return x.status, (x.read().decode() if not stream else x)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def check(name, ok, info):
    res.append(ok)
    print(("PASS " if ok else "FAIL ") + name + " | " + str(info)[:400], flush=True)


MODEL = json.loads(urllib.request.urlopen(BASE + "/v1/models", timeout=30).read())["data"][0]["id"]
msg = lambda t: [{"role": "user", "content": t}]

t = time.time()
s, b = post("/v1/chat/completions", {"model": MODEL, "messages": msg("Thủ đô Việt Nam là gì? Trả lời 1 câu."), "max_tokens": 64, "temperature": 0})
c = json.loads(b)["choices"][0]["message"]["content"] if s == 200 else b
check("chat", s == 200 and "Hà Nội" in (c or ""), (s, round(time.time() - t, 2), c))

s, x = post("/v1/chat/completions", {"model": MODEL, "messages": msg("Đếm từ 1 đến 5."), "max_tokens": 64, "temperature": 0, "stream": True}, stream=True)
if s == 200:
    parts, done = [], False
    for line in x:
        line = line.decode().strip()
        if line == "data: [DONE]":
            done = True
        elif line.startswith("data: "):
            d = json.loads(line[6:])
            parts.append(((d.get("choices") or [{}])[0].get("delta") or {}).get("content") or "")
    check("stream", done and "5" in "".join(parts), (len(parts), "".join(parts)))
else:
    check("stream", False, (s, x))

schema = {"type": "object", "properties": {"sentiment": {"type": "string", "enum": ["positive", "negative", "neutral"]}, "score": {"type": "integer", "minimum": 1, "maximum": 5}}, "required": ["sentiment", "score"], "additionalProperties": False}
s, b = post("/v1/chat/completions", {"model": MODEL, "messages": msg("Phân loại câu: 'Dịch vụ quá tệ, chờ 2 tiếng không ai nghe máy.'"), "max_tokens": 64, "temperature": 0,
                                     "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": schema}}})
try:
    o = json.loads(json.loads(b)["choices"][0]["message"]["content"])
    check("json_schema", s == 200 and o["sentiment"] == "negative" and 1 <= o["score"] <= 5, o)
except Exception as e:
    check("json_schema", False, (s, b, e))

tools = [{"type": "function", "function": {"name": "get_weather", "description": "Lấy thời tiết", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "array", "items": {"type": "string"}}}, "required": ["city"]}}}]
s, b = post("/v1/chat/completions", {"model": MODEL, "messages": msg("Thời tiết Đà Nẵng thứ 2 và thứ 3 thế nào? Gọi tool."), "tools": tools, "max_tokens": 256, "temperature": 0})
try:
    tc = json.loads(b)["choices"][0]["message"]["tool_calls"][0]["function"]
    a = json.loads(tc["arguments"])
    check("tool_call", s == 200 and tc["name"] == "get_weather" and "Nẵng" in a.get("city", ""), a)
except Exception as e:
    check("tool_call", False, (s, b, e))

qs = {"urgent": {"type": "noul", "instructions": "Needs an answer today"},
      "team": {"type": "choice", "instructions": "Which team?", "criteria": {"billing": None, "technical": "Bugs", "sales": None}},
      "mood": {"type": "score", "instructions": "Mood?", "criteria": ["Calm", "Civil", {"label": "Angry"}]}}
state = "Khách hàng: Tích hợp hóa đơn điện tử lỗi 3 ngày nay, hôm nay phải xuất hóa đơn cho đối tác, làm ăn kiểu gì vậy!"
s, b = post("/v1/systemone", {"model": MODEL, "state": state, "questions": qs})
try:
    ans = json.loads(b)["answers"]
    check("systemone_3q", s == 200 and set(ans) == set(qs), ans)
except Exception as e:
    check("systemone_3q", False, (s, b, e))

dq = [{"id": "urgent", "type": "yes_no", "question": "Needs an answer today"},
      {"id": "team", "type": "choice", "question": "Which team?", "options": [{"name": "billing"}, {"name": "technical", "description": "Bugs"}, {"name": "sales"}]},
      {"id": "mood", "type": "score", "question": "Mood?", "levels": ["Calm", "Civil", {"label": "Angry"}]}]
s2, b2 = post("/v1/decisions", {"model": MODEL, "input": state, "questions": dq})
try:
    d1, d2 = json.loads(b)["answers"], json.loads(b2)["answers"]
    check("decisions_3q", s2 == 200, d2)
    check("systemone_eq_decisions", json.dumps(d1, sort_keys=True) == json.dumps(d2, sort_keys=True), "equal" if d1 == d2 else (d1, d2))
except Exception as e:
    check("decisions_3q", False, (s2, b2, e))

# stream-abort: a request the engine rejects must surface its HTTP status, not 200 + error chunk
s, x = post("/v1/chat/completions", {"model": MODEL, "messages": msg("x " * 300000), "max_tokens": 16, "stream": True}, stream=True)
body = x if isinstance(x, str) else x.read().decode()[:300]
check("stream_abort_status", s == 400, (s, body[:300]))

# long prompt (~20K tokens): chunked prefill, tail replay / compactattn; then the same prompt again must hit the prefix cache
fact = "Mã kích hoạt của hợp đồng số 7731 là XK-4492."
filler = " ".join("Đoạn %d: báo cáo doanh thu quý, chi phí vận hành, công nợ khách hàng và kế hoạch tuyển dụng." % i for i in range(900))
long_msg = msg(filler[: len(filler) // 2] + " " + fact + " " + filler[len(filler) // 2:] + "\nMã kích hoạt của hợp đồng số 7731 là gì? Chỉ trả lời mã.")
for k in ("long_ctx", "long_ctx_cached"):
    t = time.time()
    s, b = post("/v1/chat/completions", {"model": MODEL, "messages": long_msg, "max_tokens": 32, "temperature": 0}, timeout=600)
    try:
        j = json.loads(b); u = j.get("usage") or {}
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        ok = s == 200 and "XK-4492" in j["choices"][0]["message"]["content"] and (k == "long_ctx" or cached > u["prompt_tokens"] // 2)
        check(k, ok, (round(time.time() - t, 2), u.get("prompt_tokens"), "cached", cached, j["choices"][0]["message"]["content"]))
    except Exception as e:
        check(k, False, (s, b[:300], e))

# 8 concurrent mixed requests (chat + json_schema + systemone) must all succeed
from concurrent.futures import ThreadPoolExecutor
jobs = [("/v1/chat/completions", {"model": MODEL, "messages": msg("Viết 1 câu về số %d." % i), "max_tokens": 48, "temperature": 0.7}) for i in range(4)]
jobs += [("/v1/chat/completions", {"model": MODEL, "messages": msg("Phân loại: 'Hài lòng với dịch vụ %d'" % i), "max_tokens": 64, "temperature": 0,
                                    "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": schema}}}) for i in range(2)]
jobs += [("/v1/systemone", {"model": MODEL, "state": state + " (lần %d)" % i, "questions": qs}) for i in range(2)]
t = time.time()
with ThreadPoolExecutor(8) as ex:
    out = list(ex.map(lambda j: post(*j), jobs))
check("concurrent_8", all(s == 200 for s, _ in out), (round(time.time() - t, 2), [s for s, _ in out]))

print("SUMMARY %d/%d PASS" % (sum(res), len(res)), flush=True)
