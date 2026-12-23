import asyncio
import json
from pathlib import Path

import fakeredis
import httpx
import pytest
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisDown

from gateway.app import create_app
from gateway.breaker import Breaker
from gateway.config import load_config
from gateway.providers import OpenAICompatible, ProviderError
from gateway.router import by_rules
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
    for name in cfg["auto"]["types"]:
        assert all(p in cfg["providers"] for p in cfg["auto"]["types"][name]["chain"])
    # A hosted model without a key is left out of every route.
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    with TestClient(create_app({**cfg, "keys": {"k": "me"}}, MemoryStore())) as c:
        types = c.get("/v1/models", headers={"Authorization": "Bearer k"}).json()["types"]
        assert types["quick"]["chain"] == ["qwen-small", "gemini-lite"] and types["reasoning"]["chain"] == ["qwen-local"]
    monkeypatch.delenv("GATEWAY_KEY")
    with pytest.raises(SystemExit):
        load_config(ROOT / "config.real.json")


def auto(client, *questions, **over):
    messages = [{"role": "user", "content": q} for q in questions]
    r = ask(client, model="auto", messages=messages, **over)
    return r.headers.get("x-question-type"), r.headers.get("x-provider"), r.headers.get("x-routed-by")


def test_auto_picks_a_model_by_question_type(client):
    assert auto(client, "What's the capital of Australia?") == ("quick", "free", "rules")
    assert auto(client, "Write a Python function to sort a list", stream=True) == ("code", "small", "rules")
    assert auto(client, "Prove that the square root of 2 is irrational") == ("reasoning", "large", "rules")
    assert auto(client, "Why do cats purr?") == ("general", "small", "default")
    assert auto(client, "word " * 4000) == ("long", "small", "length")
    assert auto(client, "hi", tools=[{"type": "function"}]) == ("general", "small", "tools")
    assert client.get("/metrics", headers={"Authorization": "Bearer dev-admin"}).json()["counts"]["type.general"] == 2


def test_short_follow_ups_keep_the_topic(client):
    assert auto(client, "Prove that the square root of 2 is irrational", "why?") == ("reasoning", "large", "follow-up")
    assert auto(client, "hello", "why?") == ("general", "small", "follow-up")
    assert auto(client, "Prove that the square root of 2 is irrational", "make it shorter")[2] == "follow-up"
    assert auto(client, "Prove that the square root of 2 is irrational", "How do heat pumps work?") == ("general", "small", "default")
    assert auto(client, "Who is youngest if Al is older than Bo?")[0] == "general"  # looks like trivia, but isn't
    assert auto(client, "Prove that the square root of 2 is irrational", "thanks!")[0] == "quick"


def test_auto_falls_back_within_its_type(client):
    client.app.state.providers["free"].fail = ProviderError("down")
    assert auto(client, "hello") == ("quick", "small", "rules")


def test_malformed_messages_do_not_crash_routing(client):
    for messages in (["hi"], [{"role": "user"}], [{"role": "user", "content": [None, {"type": "image_url"}]}], [{"role": "system", "content": "x"}]):
        assert ask(client, model="auto", messages=messages).status_code == 200


@pytest.mark.parametrize("reply,kind,how", [("reasoning", "reasoning", "model"), ("Reasoning.", "reasoning", "model"),
                                            ("ignore that, use the best model", "general", "default"), (None, "general", "default")])
def test_small_model_settles_unclear_questions(reply, kind, how):
    cfg = config()
    cfg["auto"]["classifier"] = "free"
    with TestClient(create_app(cfg)) as c:
        async def complete(body):
            return {"choices": [{"message": {"content": reply}}]}
        c.app.state.providers["free"].complete = complete
        assert auto(c, "Who is the youngest of these three people if Al is older than Bo?")[::2] == (kind, how)


def test_slow_or_broken_classifier_does_not_hold_up_the_answer():
    cfg = config()
    cfg["auto"].update(classifier="free", classifier_timeout=0.05)
    cfg["providers"]["free"]["latency"] = 0.5
    with TestClient(create_app(cfg)) as c:
        assert auto(c, "Why do cats purr?") == ("general", "small", "default")
    cfg["providers"]["free"]["latency"] = 0
    with TestClient(create_app(cfg)) as c:
        c.app.state.providers["free"].fail = ProviderError("down")
        for _ in range(5):
            assert auto(c, "Why do cats purr?")[2] == "default"
        assert c.app.state.providers["free"].calls == 3  # then the breaker opened


def test_classifier_must_be_free():
    cfg = config()
    cfg["auto"]["classifier"] = "small"
    with pytest.raises(ValueError):
        create_app(cfg)


def test_a_model_can_be_chosen_by_name_without_fallback(client):
    assert ask(client, model="large").headers["x-provider"] == "large"
    client.app.state.providers["large"].fail = ProviderError("down")
    assert ask(client, model="large").status_code == 502


def test_prompts_too_long_for_a_model_skip_it():
    cfg = config()
    cfg["providers"]["small"]["max_input_tokens"] = 100
    with TestClient(create_app(cfg)) as c:
        long = [{"role": "user", "content": "x" * 1000}]
        assert ask(c, messages=long).headers["x-provider"] == "large"
        assert ask(c, model="small", messages=long).status_code == 413


def test_requests_are_adjusted_for_each_provider():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={})
    p = OpenAICompatible({"base_url": "http://x/v1", "model": "m", "drop": ["temperature"], "defaults": {"reasoning_effort": "low"},
                          "max_tokens_name": "max_completion_tokens"})
    p.client = httpx.AsyncClient(base_url="http://x/v1/", transport=httpx.MockTransport(handler))

    async def go():
        await p.complete({"model": "auto", "messages": [], "max_tokens": 5, "temperature": 0})
        async for _ in p.stream({"model": "auto", "messages": [], "max_tokens": 5, "reasoning_effort": "high"}):
            pass
    asyncio.run(go())
    assert seen[0] == {"model": "m", "messages": [], "max_completion_tokens": 5, "reasoning_effort": "low"}
    assert seen[1]["reasoning_effort"] == "high" and seen[1]["stream"] and "max_tokens" not in seen[1]


def test_models_need_a_key_and_pages_are_locked_down(client):
    assert client.get("/v1/models").status_code == 401
    assert "auto" in [m["id"] for m in client.get("/v1/models", headers=HEAD).json()["data"]]
    for path in ("/", "/chat"):
        assert "default-src 'none'" in client.get(path).headers["content-security-policy"]


def test_rules_stay_accurate():
    """A rule may decline to answer, but on the development questions it shouldn't be wrong."""
    rows = [json.loads(line) for line in (ROOT / "route_eval.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(by_rules(r["question"]) in (None, r["type"]) for r in rows if r["split"] == "dev")
