"""Load-test the gateway over local HTTP with mock providers. Measures gateway behaviour, not model speed."""
import asyncio
import json
import random
import threading
import time

import httpx
import uvicorn

from gateway.app import create_app
from gateway.providers import ProviderError

PORT = 8791


async def drive(store, cache, n=1000, concurrency=10):
    rng, sem, ms, codes = random.Random(0), asyncio.Semaphore(concurrency), [], []
    prompts = [f"question {min(int(rng.expovariate(0.02)), 999)}" for _ in range(n)]  # some prompts are popular
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{PORT}", timeout=30, trust_env=False,
                                 limits=httpx.Limits(max_connections=concurrency)) as c:
        async def one(prompt):
            async with sem:
                t = time.perf_counter()
                r = await c.post("/v1/chat/completions", headers={"Authorization": "Bearer dev-key", "X-Gateway-Cache": cache},
                                 json={"model": "cheap", "messages": [{"role": "user", "content": prompt}]})
                ms.append((time.perf_counter() - t) * 1000)
                codes.append(r.status_code)
        await asyncio.gather(*(one(f"warm-up {i}") for i in range(50)))
        ms.clear(), codes.clear(), store.counts.clear(), store.spent.clear()
        t = time.perf_counter()
        await asyncio.gather(*map(one, prompts))
        total = time.perf_counter() - t
    ms.sort()
    return n / total, ms[n // 2], ms[int(n * 0.95)], codes.count(200) / n


def scenario(label, cache, break_small=False):
    with open("config.example.json", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg.update(rate_per_second=1e6, burst=1e6, daily_budget={"local-dev": 1000})
    app = create_app(cfg)
    if break_small:
        app.state.providers["small"].fail = ProviderError("down")
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="error"))
    thread = threading.Thread(target=server.run)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    try:
        rps, p50, p95, ok = asyncio.run(drive(app.state.store, cache))
    finally:
        server.should_exit = True
        thread.join()
    m = app.state.store
    print(f"{label:<24}{rps:>8.0f}{p50:>9.0f}{p95:>9.0f}{ok:>9.1%}{m.counts['cache_hit'] / 1000:>9.1%}{sum(m.spent.values()) / 1e6:>10.4f}")


if __name__ == "__main__":
    print(f"{'scenario':<24}{'req/s':>8}{'p50 ms':>9}{'p95 ms':>9}{'success':>9}{'cached':>9}{'cost':>10}")
    scenario("no cache", "off")
    scenario("cache on", "on")
    scenario("primary provider down", "off", break_small=True)
