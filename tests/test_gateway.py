import asyncio
import json
from pathlib import Path

import fakeredis
import pytest
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisDown

from gateway.app import create_app
from gateway.breaker import Breaker
from gateway.config import load_config
from gateway.providers import ProviderError
from gateway.store import MemoryStore, RedisStore

ROOT = Path(__file__).parent.parent
HEAD = {"Authorization": "Bearer dev-key"}
SMALL, LARGE = 18, 360  # micro-dollars for one mock call: 100 tokens in, 20 out


def redis_store(server=None):
    return RedisStore(fakeredis.FakeAsyncRedis(server=server, decode_responses=True))


@pytest.fixture(params=["memory", "redis"])
def store(request):
    return MemoryStore() if request.param == "memory" else redis_store()


def config(**over):
    cfg = json.loads((ROOT / "config.example.json").read_text(encoding="utf-8"))
    cfg.update({"burst": 50, "keys": {"dev-key": "a", "other": "b"}, "daily_budget": {"a": 1, "b": 1}, **over})
    for p in cfg["providers"].values():
        p["latency"] = 0
    return cfg


@pytest.fixture
def client(store):
    with TestClient(create_app(config(), store)) as c:
        yield c


def ask(client, headers=HEAD, cache=None, **over):
    return client.post("/v1/chat/completions", headers={**headers, **({"X-Gateway-Cache": cache} if cache else {})},
                       json={"model": "cheap", "messages": [{"role": "user", "content": "hi"}], **over})


def spent(client, headers=HEAD):
    return round(client.get("/v1/usage", headers=headers).json()["spent_today"] * 1e6)


def test_auth(client):
    assert ask(client, headers={}).status_code == 401
    assert client.get("/metrics", headers=HEAD).status_code == 401  # customers can't see each other's figures
    assert client.get("/metrics", headers={"Authorization": "Bearer dev-admin"}).status_code == 200


@pytest.mark.parametrize("over", [{"model": "nope"}, {"messages": []}, {"messages": "hi"}, {"n": 5}, {"max_tokens": -1}, {"max_tokens": "9"}])
def test_bad_requests_cost_nothing(client, over):
    assert ask(client, **over).status_code == 400 and spent(client) == 0


def test_routes_and_charges_actual_usage(client):
    assert ask(client).headers["x-provider"] == "small"
    assert ask(client, model="best").headers["x-provider"] == "large"
    assert spent(client) == SMALL + LARGE


def test_falls_back_then_opens_breaker(client):
    small = client.app.state.providers["small"]
    small.fail = ProviderError("down")
    for _ in range(5):
        assert ask(client).headers["x-provider"] == "large"
    assert small.calls == 3  # breaker stopped the last two
    assert spent(client) == 5 * LARGE  # money set aside for failed and skipped calls was returned


def test_timeout_keeps_the_money_set_aside(client):
    client.app.state.providers["small"].fail = ProviderError("ReadTimeout", maybe_billed=True)
    ask(client)
    assert spent(client) > LARGE


def test_bad_request_upstream_is_not_retried_and_does_not_trip_breaker(client):
    client.app.state.providers["small"].fail = ProviderError("bad", retryable=False, status=422)
    for _ in range(4):
        assert ask(client).status_code == 422
    assert client.app.state.providers["large"].calls == 0 and not client.app.state.breakers["small"].open
    assert spent(client) == 0


def test_cache_is_opt_in_free_and_tenant_scoped(client):
    assert [ask(client).headers["x-cache"] for _ in range(2)] == ["miss", "miss"]
    assert [ask(client, cache="on").headers["x-cache"] for _ in range(2)] == ["miss", "hit"]
    assert ask(client, headers={"Authorization": "Bearer other"}, cache="on").headers["x-cache"] == "miss"
    assert spent(client) == 3 * SMALL


def test_streaming_falls_back_and_charges(client):
    client.app.state.providers["small"].fail = ProviderError("down")
    r = ask(client, stream=True)
    assert r.headers["x-provider"] == "large" and r.text.endswith("data: [DONE]\n\n")
    assert spent(client) == LARGE


def test_over_budget_uses_free_models_only(store):
    cfg = config(daily_budget={"a": 0.00001})
    cfg["providers"]["small"].update(price_in=0, price_out=0)
    with TestClient(create_app(cfg, store)) as c:
        assert ask(c, model="best").headers["x-provider"] == "small"
        c.app.state.providers["small"].fail = ProviderError("down")
        r = ask(c)
        assert r.status_code == 402 and "budget" in r.json()["detail"]
        assert c.app.state.providers["large"].calls == 0 and spent(c) == 0


def test_no_budget_means_no_paid_calls(store):
    with TestClient(create_app(config(daily_budget={}), store)) as c:
        assert ask(c).status_code == 402


def test_output_length_is_capped(client):
    sent = {}
    small = client.app.state.providers["small"]
    original = small.complete

    async def spy(body):
        sent.update(body)
        return await original(body)
    small.complete = spy
    ask(client, max_completion_tokens=10**9)
    assert sent["max_tokens"] == 4096 and "max_completion_tokens" not in sent


def test_rate_limit(store):
    with TestClient(create_app(config(burst=2, rate_per_second=0.01), store)) as c:
        codes = [ask(c) for _ in range(3)]
        assert [r.status_code for r in codes] == [200, 200, 429] and int(codes[2].headers["retry-after"]) > 1


def test_two_gateways_cannot_overspend_together():
    async def go():
        server = fakeredis.FakeServer()
        a, b = redis_store(server), redis_store(server)
        held = await asyncio.gather(*((a if i % 2 else b).reserve("t", 100, 1000) for i in range(50)))
        return sum(d is not None for d in held), await a.spent_today("t")
    assert asyncio.run(go()) == (10, 1000)


def test_refuses_to_run_without_its_store():
    store = MemoryStore()

    async def down(*args):
        raise RedisDown("gone")
    store.take = down
    with TestClient(create_app(config(), store)) as c:
        assert ask(c).status_code == 503 and c.app.state.providers["small"].calls == 0


def test_bucket_refills():
    now = [0.0]
    s = MemoryStore(clock=lambda: now[0])

    async def take():
        return await s.take("k", 1, 2)
    assert [asyncio.run(take()) for _ in range(3)] == [0, 0, 1]
    now[0] = 1
    assert asyncio.run(take()) == 0


def test_breaker_allows_one_trial_after_cooldown():
    now = [0.0]
    b = Breaker(threshold=1, cooldown=10, clock=lambda: now[0])
    b.record(False)
    assert not b.allow()
    now[0] = 10
    assert b.allow() and not b.allow()


def test_real_config_loads_from_environment(monkeypatch):
    for k in ("GATEWAY_KEY", "GATEWAY_ADMIN_KEY", "REDIS_URL", "OLLAMA_MODEL"):
        monkeypatch.setenv(k, 'x"' + k)
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    cfg = load_config(ROOT / "config.real.json")
    assert cfg["admin_key"] == 'x"GATEWAY_ADMIN_KEY'
    assert cfg["providers"]["qwen-local"]["base_url"] == "http://localhost:11434/v1"
    assert all(p in cfg["providers"] for r in cfg["routes"].values() for p in r)
    monkeypatch.delenv("GATEWAY_KEY")
    with pytest.raises(SystemExit):
        load_config(ROOT / "config.real.json")
