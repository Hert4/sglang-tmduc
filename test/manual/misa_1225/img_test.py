"""Image checks for /v1/systemone assets, images, /v1/decisions images and vision chat. python3 img_test.py [base_url]"""
import base64, io, json, sys, urllib.error, urllib.request
from PIL import Image, ImageDraw, ImageFont

B = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:30000"
M = json.loads(urllib.request.urlopen(B + "/v1/models").read())["data"][0]["id"]
res = []


def png(draw):
    im = Image.new("RGB", (448, 448), "white"); draw(ImageDraw.Draw(im))
    buf = io.BytesIO(); im.save(buf, "PNG"); return base64.b64encode(buf.getvalue()).decode()


red = png(lambda d: d.rectangle([64, 64, 384, 384], fill=(220, 20, 20)))
blue = png(lambda d: d.rectangle([64, 64, 384, 384], fill=(20, 40, 220)))
num = png(lambda d: d.text((40, 160), "4492", fill="black", font=ImageFont.load_default(size=150)))
asset = lambda b: {"type": "image", "format": "png", "data_base64": b}


def post(path, body):
    r = urllib.request.Request(B + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        return 200, json.loads(urllib.request.urlopen(r, timeout=300).read())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:300]


def check(name, ok, info):
    res.append(ok); print(("PASS " if ok else "FAIL ") + name + " | " + str(info)[:300], flush=True)


# assets in the state: same question, red vs blue image
for ref, b, want in (("cam-red", red, True), ("cam-blue", blue, False)):
    s, j = post("/v1/systemone", {"model": M, "state": {"camera": ref}, "assets": {ref: asset(b)},
                                  "questions": {"red": {"type": "noul", "instructions": "Is the large square in the camera image red?"}}})
    p = j["answers"]["red"]["noul"] if s == 200 else None
    check("assets_state_" + ref, s == 200 and (p > 0.5) == want, (s, p if s == 200 else j))

# assets as option descriptions: which option shows the red square
s, j = post("/v1/systemone", {"model": M, "state": "Pick the option whose picture shows a red square.",
                              "assets": {"pic-a": asset(blue), "pic-b": asset(red)},
                              "questions": {"which": {"type": "choice", "instructions": "Which option shows a red square?",
                                                      "criteria": {"first": "pic-a", "second": "pic-b"}}}})
check("assets_in_options", s == 200 and j["answers"]["which"]["choice"] == "second", (s, j["answers"]["which"] if s == 200 else j))

# text read from an asset image, plus a text-only question in the same request
s, j = post("/v1/systemone", {"model": M, "state": {"scan": "scan-1", "note": "Khách gửi ảnh hóa đơn."}, "assets": {"scan-1": asset(num)},
                              "questions": {"number": {"type": "choice", "instructions": "Which number is written in the scan image?",
                                                       "criteria": {"4492": None, "7731": None, "1205": None}},
                                            "invoice": {"type": "noul", "instructions": "Did the customer send an invoice photo?"}}})
check("assets_read_number", s == 200 and j["answers"]["number"]["choice"] == "4492", (s, j["answers"] if s == 200 else j))

# images field (SGLang extension) on /v1/systemone and /v1/decisions
s, j = post("/v1/systemone", {"model": M, "state": "Look at the image.", "images": ["data:image/png;base64," + red],
                              "questions": {"red": {"type": "noul", "instructions": "Is the large square red?"}}})
check("systemone_images_field", s == 200 and j["answers"]["red"]["noul"] > 0.5, (s, j["answers"] if s == 200 else j))
s, j = post("/v1/decisions", {"model": M, "input": "Look at the image.", "images": ["data:image/png;base64," + blue],
                              "questions": [{"id": "red", "type": "yes_no", "question": "Is the large square red?"}]})
check("decisions_images_field", s == 200 and j["answers"]["red"]["probabilities"]["no"] > 0.5, (s, j["answers"] if s == 200 else j))

# vision chat
s, j = post("/v1/chat/completions", {"model": M, "max_tokens": 32, "temperature": 0, "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + num}}, {"type": "text", "text": "What number is written? Answer with the number only."}]}]})
c = j["choices"][0]["message"]["content"] if s == 200 else j
check("chat_vision_number", s == 200 and "4492" in c, (s, c))

# refusals: unreferenced asset, bad base64
s, j = post("/v1/systemone", {"model": M, "state": "no reference here", "assets": {"orphan": asset(red)}, "questions": {"q": {"type": "noul", "instructions": "Ok?"}}})
check("refuse_unreferenced_asset", s == 400, (s, j))
s, j = post("/v1/systemone", {"model": M, "state": {"c": "bad-1"}, "assets": {"bad-1": {"type": "image", "format": "png", "data_base64": "abc="}}, "questions": {"q": {"type": "noul", "instructions": "Ok?"}}})
check("refuse_bad_base64", s == 400, (s, j))

print("SUMMARY %d/%d PASS" % (sum(res), len(res)), flush=True)
