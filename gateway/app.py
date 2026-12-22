import hashlib
import json
import logging
import math
import os
import time
from contextlib import asynccontextmanager
from importlib.resources import files

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from redis.exceptions import RedisError

from .breaker import Breaker
from .config import load_config
from .providers import ProviderError, make
from .store import make_store

log = logging.getLogger("gateway")


def create_app(cfg, store=None):
    store = store or make_store(cfg.get("redis_url"))
    providers = {n: make(c) for n, c in cfg["providers"].items()}
    breakers = {n: Breaker(cooldown=cfg.get("breaker_cooldown_seconds", 30)) for n in providers}

    @asynccontextmanager
    async def lifespan(app):
        yield
        for p in providers.values():
            await p.close()
        await store.close()

    app = FastAPI(title="LLM gateway", lifespan=lifespan)
    app.state.providers, app.state.breakers, app.state.store = providers, breakers, store

    @app.exception_handler(RedisError)
    async def store_down(request, exc):
        # Fail closed: without the store, spending limits can't be enforced.
        return JSONResponse({"detail": "gateway state is unavailable"}, 503)

    def authenticate(authorization):
        tenant = cfg["keys"].get((authorization or "").removeprefix("Bearer "))
        if not tenant:
            raise HTTPException(401, "invalid API key")
        return tenant

    def budget(tenant):
        """Daily limit in micro-dollars. Tenants without one can only use free models."""
        return round(cfg.get("daily_budget", {}).get(tenant, 0) * 1e6)

    def cost(name, usage):
        c = cfg["providers"][name]
        return math.ceil((usage.get("prompt_tokens") or 0) * c["price_in"] + (usage.get("completion_tokens") or 0) * c["price_out"])

    def prepare(name, body):
        """Cap the output length and work out the most the call could cost."""
        cap = min(body.get("max_tokens") or math.inf, cfg["providers"][name].get("max_output_tokens", 4096))
        # Two bytes per token overestimates ordinary text, which is the safe direction.
        prompt = len(json.dumps(body["messages"], ensure_ascii=False).encode()) // 2 + 1
        return {**body, "max_tokens": cap}, cost(name, {"prompt_tokens": prompt, "completion_tokens": cap})

    async def attempt(tenant, chain, body, call):
        """Try providers in order. Skip any that would break the budget or has an open breaker."""
        last = None
        for name in chain:
            request, worst = prepare(name, body)
            day = None
            if worst:
                day = await store.reserve(tenant, worst, budget(tenant))
                if day is None:
                    await store.count(f"over_budget.{name}")
                    last = ProviderError("daily budget reached, and no free model is available", status=402)
                    continue
            if not breakers[name].allow():
                await store.count(f"skipped.{name}")
                if day:
                    await store.adjust(tenant, day, -worst)
                last = last or ProviderError("all providers are unavailable", status=503)
                continue
            try:
                result = await call(providers[name], request)
            except ProviderError as e:
                await store.count(f"error.{name}")
                breakers[name].record(not e.retryable)  # a caller's bad request isn't the provider's fault
                if day and not e.maybe_billed:
                    await store.adjust(tenant, day, -worst)
                if not e.retryable:
                    raise HTTPException(e.status, str(e))
                last = e if last is None or last.status != 402 else last
                continue
            breakers[name].record(True)
            await store.count(f"ok.{name}")
            return name, (day, worst), result
        raise HTTPException(last.status, str(last))

    @app.get("/healthz")
    async def healthz():
        return {"ok": bool(await store.ping())}

    @app.get("/", response_class=HTMLResponse)
    async def dashboard():
        return files("gateway").joinpath("dashboard.html").read_text(encoding="utf-8")

    @app.get("/metrics")
    async def metrics(authorization: str | None = Header(None)):
        if not cfg.get("admin_key") or authorization != f"Bearer {cfg['admin_key']}":
            raise HTTPException(401, "admin key required")
        return {**await store.snapshot(), "daily_budget": {t: budget(t) for t in cfg["keys"].values()},
                "breakers_open": [n for n, b in breakers.items() if b.open]}

    @app.get("/v1/usage")
    async def usage(authorization: str | None = Header(None)):
        tenant = authenticate(authorization)
        return {"tenant": tenant, "spent_today": await store.spent_today(tenant) / 1e6, "daily_budget": budget(tenant) / 1e6}

    @app.post("/v1/chat/completions")
    async def completions(request: Request, authorization: str | None = Header(None), x_gateway_cache: str | None = Header(None)):
        start, tenant = time.perf_counter(), authenticate(authorization)
        wait = await store.take(tenant, cfg["rate_per_second"], cfg["burst"])
        if wait:
            await store.count("rate_limited")
            raise HTTPException(429, "rate limit exceeded", {"Retry-After": str(int(wait) + 1)})
        try:
            body = await request.json()
            chain = cfg["routes"][body["model"]]
        except (ValueError, KeyError, TypeError):
            raise HTTPException(400, f"model must be one of {sorted(cfg['routes'])}")
        if not isinstance(body.get("messages"), list) or not body["messages"]:
            raise HTTPException(400, "messages must be a non-empty list")
        if body.get("n", 1) != 1:
            raise HTTPException(400, "n must be 1")  # several answers would cost more than was set aside
        if "max_completion_tokens" in body:
            body["max_tokens"] = body.pop("max_completion_tokens")
        limit = body.get("max_tokens")
        if limit is not None and (type(limit) is not int or limit < 1):
            raise HTTPException(400, "max_tokens must be a positive whole number")

        async def finish(name, held, usage):
            """Swap the amount set aside for the real cost. If usage is unknown, keep the full amount."""
            day, worst = held
            actual = cost(name, usage) if usage else worst
            if day and actual != worst:
                await store.adjust(tenant, day, actual - worst)
            ms = (time.perf_counter() - start) * 1000
            await store.observe(ms)
            # Prompts and replies are deliberately not logged.
            log.info(json.dumps({"tenant": tenant, "provider": name, "ms": round(ms, 1), "cost_usd": actual / 1e6}))

        if body.get("stream"):
            async def open_stream(p, req):
                gen = p.stream(req)
                try:
                    return await anext(gen), gen  # fallback is only possible before the first byte is sent
                except StopAsyncIteration:
                    raise ProviderError("upstream sent an empty stream", maybe_billed=True) from None
            name, held, (first, rest) = await attempt(tenant, chain, body, open_stream)

            async def relay():
                used = {}
                try:
                    yield first
                    async for chunk in rest:
                        if '"usage"' in chunk:
                            try:
                                used = json.loads(chunk.removeprefix("data:")).get("usage") or used
                            except ValueError:
                                pass
                        yield chunk
                except ProviderError as e:
                    breakers[name].record(False)
                    await store.count(f"stream_broken.{name}")
                    yield "data: " + json.dumps({"error": {"message": str(e)}}) + "\n\n"
                finally:
                    await finish(name, held, used)
            return StreamingResponse(relay(), media_type="text/event-stream", headers={"X-Provider": name})

        key = None
        if x_gateway_cache == "on":  # callers opt in; scoped per tenant so customers never share replies
            key = hashlib.sha256(json.dumps([tenant, body], sort_keys=True).encode()).hexdigest()
            if hit := await store.cache_get(key):
                await store.count("cache_hit")
                await store.observe((time.perf_counter() - start) * 1000)
                return JSONResponse(hit, headers={"X-Cache": "hit"})
        name, held, result = await attempt(tenant, chain, body, lambda p, req: p.complete(req))
        await finish(name, held, result.get("usage") or {})
        if key:
            await store.cache_put(key, result, cfg["cache_ttl_seconds"])
        return JSONResponse(result, headers={"X-Provider": name, "X-Cache": "miss"})

    return app


def from_env():
    """uvicorn --factory gateway.app:from_env"""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return create_app(load_config(os.environ.get("GATEWAY_CONFIG", "config.example.json")))
