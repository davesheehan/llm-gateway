import asyncio
import json
import os

import httpx


class ProviderError(Exception):
    """Upstream failure. Only retryable errors move on to the next provider.

    maybe_billed: the provider may have done the work (a timeout, say), so the money set aside is kept.
    """

    def __init__(self, message, retryable=True, status=502, maybe_billed=False):
        super().__init__(message)
        self.retryable, self.status, self.maybe_billed = retryable, status, maybe_billed


def _failure(e):
    never_sent = isinstance(e, (httpx.ConnectError, httpx.ConnectTimeout))
    return ProviderError(type(e).__name__, maybe_billed=not never_sent)


class Mock:
    """Fake provider with configurable latency, for tests and load tests."""

    def __init__(self, cfg):
        self.cfg, self.fail, self.calls = cfg, None, 0

    async def complete(self, body):
        self.calls += 1
        await asyncio.sleep(self.cfg.get("latency", 0))
        if self.fail:
            raise self.fail
        return {"object": "chat.completion", "model": self.cfg["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "mock reply"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20}}

    async def close(self):
        pass

    async def stream(self, body):
        await self.complete(body)
        for word in ("mock ", "reply"):
            yield "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": word}}]}) + "\n\n"
        yield "data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 20}}) + "\n\n"
        yield "data: [DONE]\n\n"


class OpenAICompatible:
    def __init__(self, cfg):
        self.cfg = cfg
        key = os.environ.get(cfg.get("api_key_env", ""), "")
        self.client = httpx.AsyncClient(base_url=cfg["base_url"].rstrip("/") + "/", timeout=httpx.Timeout(cfg.get("timeout", 60), connect=5),
                                        headers={"Authorization": f"Bearer {key}"} if key else {})

    def _body(self, body):
        """Fit the request to this provider: some reject settings that others need."""
        body = {**self.cfg.get("defaults", {}), **{k: v for k, v in body.items() if k not in self.cfg.get("drop", [])}, "model": self.cfg["model"]}
        if self.cfg.get("max_tokens_name") and "max_tokens" in body:
            body[self.cfg["max_tokens_name"]] = body.pop("max_tokens")
        return body

    @staticmethod
    def _check(r):
        if r.status_code >= 400:
            # A bad request fails everywhere, so don't spend money retrying it elsewhere.
            retry = r.status_code in (401, 403, 404, 408, 429) or r.status_code >= 500
            raise ProviderError(f"upstream returned {r.status_code}", retry, 502 if retry else r.status_code)

    async def complete(self, body):
        try:
            r = await self.client.post("chat/completions", json=self._body(body))
            self._check(r)
            return r.json()
        except (httpx.HTTPError, ValueError) as e:
            raise _failure(e) from e

    async def close(self):
        await self.client.aclose()

    async def stream(self, body):
        body = {**self._body(body), "stream": True, "stream_options": {"include_usage": True}}
        try:
            async with self.client.stream("POST", "chat/completions", json=body) as r:
                self._check(r)
                async for line in r.aiter_lines():
                    if line:
                        yield line + "\n\n"
        except httpx.HTTPError as e:
            raise _failure(e) from e


def make(cfg):
    return Mock(cfg) if cfg["base_url"] == "mock" else OpenAICompatible(cfg)
