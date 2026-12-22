"""Send steady traffic to both gateways while you stop a provider. Standard library only.

python failover_test.py --env gateway.env --seconds 90
"""
import argparse
import json
import statistics
import time
import urllib.error
import urllib.request
from collections import defaultdict


def ask(url, key, model):
    body = json.dumps({"model": model, "max_tokens": 1000, "messages": [{"role": "user", "content": "Reply with the word OK."}]}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body, {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            r.read()
            result = r.headers["X-Provider"]
    except urllib.error.HTTPError as e:
        result = f"FAILED {e.code} {e.read(200).decode(errors='replace')}"
    except OSError as e:
        result = f"FAILED {e}"
    return result, time.perf_counter() - start


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="gateway.env")
    # 127.0.0.1, not localhost: Windows can try IPv6 first and add about 2 seconds to every request.
    p.add_argument("--urls", nargs="+", default=["http://127.0.0.1:8000", "http://127.0.0.1:8001"])
    p.add_argument("--model", default="local-first")
    p.add_argument("--seconds", type=float, default=90)
    p.add_argument("--every", type=float, default=2)
    a = p.parse_args()
    with open(a.env, encoding="utf-8-sig") as f:
        env = dict(line.strip().split("=", 1) for line in f if "=" in line and not line.startswith("#"))
    begin, seen, i = time.monotonic(), defaultdict(list), 0
    while (now := time.monotonic() - begin) < a.seconds:
        url = a.urls[i % len(a.urls)]
        result, took = ask(url, env["GATEWAY_KEY"].strip(), a.model)
        seen["FAILED" if result.startswith("FAILED") else result].append(took)
        print(f"{now:6.1f}s  {url[-4:]}  {result:<12} {took:.2f}s", flush=True)
        i += 1
        time.sleep(max(0, a.every - took))
    print()
    for name, times in seen.items():
        print(f"{name}: {len(times)} requests, median {statistics.median(times):.2f}s, slowest {max(times):.2f}s")
    print(f"Succeeded: {i - len(seen['FAILED'])} of {i}")


if __name__ == "__main__":
    main()
