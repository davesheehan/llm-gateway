"""Shared state: rate limits, spending, cache and metrics.

MemoryStore is for one process. RedisStore lets several gateways enforce the same limits.
Money is held in whole micro-dollars, because tokens x (dollars per million tokens) = micro-dollars.
"""
import json
import time
from collections import Counter, OrderedDict, deque
from datetime import datetime, timezone

LATENCIES = 5000  # recent samples kept


def today():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def percentiles(xs):
    xs = sorted(xs)
    return {f"p{q}": round(xs[min(len(xs) - 1, len(xs) * q // 100)], 1) if xs else None for q in (50, 95, 99)}


class MemoryStore:
    def __init__(self, clock=time.time, day=today):
        self.clock, self.day = clock, day
        self.buckets, self.spent, self.counts = {}, Counter(), Counter()
        self.cached, self.ms = OrderedDict(), deque(maxlen=LATENCIES)

    async def take(self, tenant, rate, burst):
        """Token bucket. Return 0 if allowed, else seconds to wait."""
        now = self.clock()
        tokens, last = self.buckets.get(tenant, (burst, now))
        tokens = min(burst, tokens + max(0, now - last) * rate)
        ok = tokens >= 1
        self.buckets[tenant] = (tokens - ok, now)
        return 0 if ok else (1 - tokens) / rate

    async def reserve(self, tenant, micros, limit):
        """Set money aside before calling a paid model. Return the day charged, or None if over the limit."""
        day = self.day()
        if self.spent[day, tenant] + micros > limit:
            return None
        self.spent[day, tenant] += micros
        return day

    async def adjust(self, tenant, day, micros):
        self.spent[day, tenant] += micros

    async def spent_today(self, tenant):
        return self.spent[self.day(), tenant]

    async def cache_get(self, key):
        expires, value = self.cached.get(key, (0, None))
        return value if self.clock() < expires else None

    async def cache_put(self, key, value, ttl):
        self.cached[key] = (self.clock() + ttl, value)
        self.cached.move_to_end(key)
        while len(self.cached) > 10_000:
            self.cached.popitem(last=False)

    async def count(self, name):
        self.counts[name] += 1

    async def observe(self, ms):
        self.ms.append(ms)

    async def snapshot(self):
        day = self.day()
        return {"counts": dict(self.counts), "latency_ms": percentiles(self.ms),
                "spent_today": {t: v for (d, t), v in self.spent.items() if d == day}}

    async def ping(self):
        return True

    async def close(self):
        pass


# Lua scripts run atomically in Redis, so two gateways can't both spend the last of a budget.
TAKE = """
local t = redis.call('TIME'); local now = t[1] + t[2] / 1000000
local rate, burst = tonumber(ARGV[1]), tonumber(ARGV[2])
local s = redis.call('HMGET', KEYS[1], 'tokens', 'at')
local tokens = tonumber(s[1]) or burst
tokens = math.min(burst, tokens + math.max(0, now - (tonumber(s[2]) or now)) * rate)
local wait = 0
if tokens >= 1 then tokens = tokens - 1 else wait = (1 - tokens) / rate end
redis.call('HSET', KEYS[1], 'tokens', tostring(tokens), 'at', string.format('%.6f', now))
redis.call('EXPIRE', KEYS[1], math.ceil(burst / rate) + 60)
return tostring(wait)
"""
RESERVE = """
local spent = tonumber(redis.call('HGET', KEYS[1], ARGV[1]) or '0')
if spent + tonumber(ARGV[2]) > tonumber(ARGV[3]) then return 0 end
redis.call('HINCRBY', KEYS[1], ARGV[1], ARGV[2])
redis.call('EXPIRE', KEYS[1], 172800)
return 1
"""


class RedisStore:
    def __init__(self, client, prefix="gw:", day=today):
        self.r, self.p, self.day = client, prefix, day
        self._take, self._reserve = client.register_script(TAKE), client.register_script(RESERVE)

    async def take(self, tenant, rate, burst):
        return float(await self._take(keys=[f"{self.p}bucket:{tenant}"], args=[rate, burst]))

    async def reserve(self, tenant, micros, limit):
        day = self.day()
        return day if await self._reserve(keys=[f"{self.p}spent:{day}"], args=[tenant, micros, limit]) else None

    async def adjust(self, tenant, day, micros):
        await self.r.hincrby(f"{self.p}spent:{day}", tenant, micros)

    async def spent_today(self, tenant):
        return int(await self.r.hget(f"{self.p}spent:{self.day()}", tenant) or 0)

    async def cache_get(self, key):
        value = await self.r.get(f"{self.p}cache:{key}")
        return json.loads(value) if value else None

    async def cache_put(self, key, value, ttl):
        await self.r.set(f"{self.p}cache:{key}", json.dumps(value), ex=ttl)

    async def count(self, name):
        await self.r.hincrby(f"{self.p}counts", name, 1)

    async def observe(self, ms):
        await self.r.lpush(f"{self.p}ms", round(ms, 1))
        await self.r.ltrim(f"{self.p}ms", 0, LATENCIES - 1)

    async def snapshot(self):
        counts, spent = await self.r.hgetall(f"{self.p}counts"), await self.r.hgetall(f"{self.p}spent:{self.day()}")
        ms = await self.r.lrange(f"{self.p}ms", 0, -1)
        return {"counts": {k: int(v) for k, v in counts.items()}, "latency_ms": percentiles([float(x) for x in ms]),
                "spent_today": {k: int(v) for k, v in spent.items()}}

    async def ping(self):
        return await self.r.ping()

    async def close(self):
        await self.r.aclose()


def make_store(url):
    if not url:
        return MemoryStore()
    import redis.asyncio
    return RedisStore(redis.asyncio.from_url(url, decode_responses=True, socket_timeout=5, socket_connect_timeout=5))
