"""How often does the router pick the right type, and what does that do to cost?

python route_eval.py                                            # rules only, no models needed
python route_eval.py --classifier http://127.0.0.1:11434/v1     # rules, then the small local model
"""
import argparse
import asyncio
import json
from collections import Counter

from gateway.breaker import Breaker
from gateway.providers import OpenAICompatible
from gateway.router import TYPES, Router

TOKENS_IN, TOKENS_OUT = 300, 500  # assumed size of a typical exchange, for the cost estimate


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--classifier", help="base URL of the server that runs the small model")
    p.add_argument("--model", default="qwen3.5:4b")
    p.add_argument("--split", default="test", choices=["dev", "test"])
    p.add_argument("--misses", action="store_true")
    a = p.parse_args()
    with open("config.real.json", encoding="utf-8") as f:
        cfg = json.load(f)
    with open("route_eval.jsonl", encoding="utf-8") as f:
        rows = [r for r in map(json.loads, f) if r["split"] == a.split]
    providers = {"c": OpenAICompatible({"base_url": a.classifier, "model": a.model, "defaults": {"reasoning_effort": "none"}})} if a.classifier else {}
    # A long timeout, so a model that is still loading isn't scored as wrong.
    router = Router({**cfg["auto"], "classifier": "c", "classifier_timeout": 60}, providers, {"c": Breaker()})
    how, right, table = Counter(), Counter(), {t: Counter() for t in TYPES}
    for r in rows:
        got, via = await router.choose({"messages": [{"role": "user", "content": r["question"]}]}, 0)
        how[via] += 1
        right[via] += got == r["type"]
        table[r["type"]][got] += 1
        if a.misses and got != r["type"]:
            print(f"{r['type']:>10} -> {got:<10} ({via}) {r['question']}")
    print(f"{a.split}: {sum(right.values())} of {len(rows)} right")
    for via in how:
        print(f"  decided by {via}: {right[via]} of {how[via]}")
    print(f"\n{'actual':<11}" + "".join(f"{t:>11}" for t in TYPES))
    for t, row in table.items():
        print(f"{t:<11}" + "".join(f"{row[g]:>11}" for g in TYPES))

    def price(name):
        c = cfg["providers"][name]
        return (TOKENS_IN * c["price_in"] + TOKENS_OUT * c["price_out"]) / 1e6
    routed = sum(price(cfg["auto"]["types"][g]["chain"][0]) * n for row in table.values() for g, n in row.items()) / len(rows)
    top = max(map(price, cfg["providers"]))
    print(f"\nEstimated cost per 1,000 questions: ${routed * 1000:.2f} routed, ${top * 1000:.2f} all on the dearest model")
    for c in providers.values():
        await c.close()


if __name__ == "__main__":
    asyncio.run(main())
