"""Call both APIs on the same server using the Python standard library."""
import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--url", default="http://127.0.0.1:8080")
args = parser.parse_args()


def post(route, payload):
    request = Request(args.url.rstrip("/") + route, data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        return json.load(response)


decision = post("/v1/systemone", json.loads(Path(__file__).with_name("request.json").read_text()))
print(json.dumps(decision, ensure_ascii=False, indent=2))
assert decision["usage"]["output_tokens"] == 0
chat = post("/v1/chat/completions", {"model": "gemma", "messages": [
    {"role": "user", "content": "Explique en une phrase comment demander un remboursement."}],
    "max_tokens": 100})
print(chat["choices"][0]["message"]["content"])
