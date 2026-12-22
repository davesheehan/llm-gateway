# LLM gateway

One OpenAI-style endpoint in front of several AI models, local or hosted. If one fails, requests move to the next.
Each customer has a daily spending limit that holds even when several gateways run at once.

```
app -> gateway A or B -> Qwen (local, free) -> Claude (hosted, paid)
             |
           Redis: spending, rate limits, cache, metrics
```

## Run it with real models

Needs Docker and [Ollama](https://ollama.com). Copy `gateway.env.example` to `gateway.env`, fill it in, then:

```
docker compose up --build -d
python failover_test.py          # stop Ollama while this runs
docker compose down
```

The gateways are at http://localhost:8000 and http://localhost:8001. Open either in a browser for the dashboard.
They only accept connections from this computer.

Any OpenAI-style client works. On Windows, use `127.0.0.1` rather than `localhost` in client settings to avoid a delay. Use a route as the model name: `local-first`, `claude-first` or `local-only`.
`max_tokens` is capped at 4,096, and `X-Gateway-Cache: on` reuses the reply to an identical request.

## Run it without Docker or keys

```
pip install -e ".[dev]"
pytest
python loadtest.py
uvicorn --factory gateway.app:from_env     # mock models, key: dev-key, admin key: dev-admin
```

## Results

Load test: 1,000 requests, 10 at a time, one gateway, in-memory state. Mock models take 50 ms (small) and 200 ms (large).

| Scenario | Requests/s | Median | 95th percentile | Success | Cost (mock prices) |
|---|---|---|---|---|---|
| No cache | 188 | 52 ms | 55 ms | 100% | 0.0180 |
| Cache on (81% repeats) | 384 | 19 ms | 66 ms | 100% | 0.0035 |
| First provider down | 49 | 203 ms | 206 ms | 100% | 0.3600 |

Failover kept every request working but cost 20 times more, which is why spending limits were added.

Failover rehearsal: two gateways sharing an emulated Redis, with stand-in models. The first provider was stopped and
restarted during 38 requests. All 38 succeeded, 24 of them on the backup, and traffic returned after the restart.

**Failover between real models**, 22 December 2026. Two gateways in Docker sent requests to Qwen 3.8 27B on an RTX 5080,
with Claude Sonnet 5.6 as the backup. Ollama was stopped and restarted during a two-minute run:

| Phase | Answered by | Requests | Failed |
|---|---|---|---|
| Ollama running | Qwen | 9 | 0 |
| Ollama stopped | Claude | 22 | 0 |
| Ollama restarted | Qwen | 8 | 0 |

A shorter second run measured response times for a one-word reply (14 requests, none failed):

| | Time |
|---|---|
| Qwen, median of 9 | 1.12 s |
| Claude, median of 5 | 0.55 s |
| First request after Ollama stopped | 1.45 s |
| First request after Ollama restarted (model loading) | 7.26 s |

The requests were sent one at a time, so these runs show failover, not performance under load.

**A real application during an outage.** A [warranty claims agent](https://github.com/davesheehan/warranty-claims-agent)
sent its 26 model calls through the gateway while Ollama was shut down. Qwen answered 11 and Claude 15, and all 52 claim
decisions stayed correct. Across every real-model run that day, 42 Claude calls cost $0.0193.

## Design decisions

- **Reserve, then settle.** The most a call could cost is set aside first and corrected afterwards. Checking the total
  only after each call would let simultaneous requests overspend.
- **Redis scripts make each check atomic.** In a test, two gateways making 50 simultaneous requests stopped exactly at the limit.
- **At the limit, free models still work.** Paid ones are skipped, and if nothing free is available the caller gets a 402.
- **Unknown cost counts as full cost.** If a call times out, the provider may still charge, so the reservation is kept.
- **No Redis, no service.** Requests get a 503, because limits couldn't be enforced.
- **Circuit breakers are per gateway.** One gateway's network trouble shouldn't cut off a provider for the others.
- **Streams only switch provider before the first word.** Switching later would splice two different answers.
- **Prompts and replies are never logged.** The opt-in cache does store replies in Redis until they expire.

## Limitations

- The limit is strong, not absolute. Prompt size is estimated before the call, so unusual text could go slightly over.
- Prices are typed into the config. Check them against the provider's price list.
- Keys are held in the config rather than a secrets manager, and there's no HTTPS. Add both before exposing this to a network.
- Failover changes the model, so answers can change too. Evaluate an application on every model in its route.
- One Redis is a single point of failure.
