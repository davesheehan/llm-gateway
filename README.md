# LLM gateway

One OpenAI-style endpoint, and a chat page, in front of several AI models, local or hosted. Each question goes to the
cheapest model that suits it. If one fails, requests move to the next.
Each customer has a daily spending limit that holds even when several gateways run at once.

```
chat page or app -> gateway A or B -> what type of question? -> cheapest suitable model -> backups
                          |
                        Redis: spending, rate limits, cache, metrics
```

| Type of question | First choice | Backups, in order |
|---|---|---|
| Quick answer | Qwen 3.5 4B (local) | Claude Haiku 5.5, GPT-6 Luna, Gemini 3.1 Flash-Lite |
| Writing | Qwen 3.5 9B (local) | Claude Haiku 5.5, GPT-6 Luna, Gemini 3.1 Flash-Lite |
| Explanation, or unsure | Claude Haiku 5.5 | GPT-6 Luna, Gemini 3.1 Flash-Lite, Qwen 3.5 9B |
| Code | Claude Haiku 5.5 | GPT-6 Luna, Claude Sonnet 5.6, Qwen 3.8 27B (local) |
| Reasoning | Claude Sonnet 5.6 | GPT-6 Luna, Claude Haiku 5.5, Qwen 3.8 27B (local) |
| Long text | Claude Haiku 5.5 | GPT-6 Luna, Gemini 3.1 Flash-Lite, Claude Sonnet 5.6 |

Change these in the `auto` section of `config.real.json`.

## Run it with real models

Needs Docker and [Ollama](https://ollama.com). Copy `gateway.env.example` to `gateway.env`, fill it in, then:

```
ollama pull qwen3.5:4b
ollama pull qwen3.5:9b
docker compose up --build -d
python failover_test.py          # stop Ollama while this runs
docker compose down
```

The gateways are at http://localhost:8000 and http://localhost:8001. Add `/chat` for the chat page, or open the address
alone for the dashboard. The OpenAI and Gemini keys are optional, and models without a key are left out.
They only accept connections from this computer.

Any OpenAI-style client works. On Windows, use `127.0.0.1` rather than `localhost` in client settings to avoid a delay. The model name can be `auto`, a route
(`local-first`, `claude-first`, `local-only`) or one model from the config, such as `claude-haiku`, which has no backup.
With `auto`, the `X-Question-Type` and `X-Routed-By` response headers say what was decided and how.
`max_tokens` is capped at 4,096, and `X-Gateway-Cache: on` reuses the reply to an identical request.

## Run it without Docker or keys

```
pip install -e ".[dev]"
pytest
python loadtest.py
python route_eval.py --misses              # how often the router picks the right type
uvicorn --factory gateway.app:from_env     # mock models, key: dev-key, admin key: dev-admin
```

## Results

**Routing.** 85 labelled questions: 35 used while writing the rules, and 50 held out and scored afterwards.

| 50 held-out questions | Rules only | Rules, then Qwen 3.5 4B |
|---|---|---|
| Matched by a rule | 28 of 28 | 28 of 28 |
| Not matched by a rule | 10 of 22 (sent to the default) | 19 of 22 (sorted by the model) |
| All | 38 of 50 | **47 of 50** |
| Estimated cost per 1,000 questions | $0.62 | $1.11 |

Sending everything to Sonnet would cost an estimated $5.60, so routing saves about 80%. The estimates assume 300 tokens in and
500 out per question. Better routing costs more than rules alone because it stops sending reasoning questions to a cheaper model.

All three misses were sent to Writing, which uses a local model. The one that matters is a request to plan a warehouse
migration, which should have gone to Sonnet. With only 50 questions, the true accuracy could be anywhere from about 84% to 98%.

Repeat it with Ollama running:

```
docker compose run --rm gateway-a python route_eval.py --misses --classifier http://host.docker.internal:11434/v1
```

AI wrote both the questions and the rules, so real questions will probably score lower. This measures the choice of
type, not the quality of the answers.

**Answer quality.** Not measured yet. `quality_eval.py` asks 30 questions twice, once with routing and once on Sonnet, then
hides which is which while a person picks the better answer. A model can judge the same pairs, in both orders, to show how far it
agrees with a person. Pairs that went to Sonnet both times aren't judged.

```
docker compose build quality
docker compose run --rm quality collect
docker compose run --rm --service-ports quality judge      # then open http://127.0.0.1:8010
docker compose run --rm quality auto
docker compose run --rm quality report
```

**Which model for which job.** Not measured yet. `model_eval.py` puts the same questions to every model on a route and marks
each answer against written criteria. There are 112 questions of the kind employees ask an internal assistant, in the six
types the gateway routes: 20 each, and 12 on long documents.

- An answer passes only if it meets every required criterion. Desirable ones are reported separately.
- Several questions have no answer the model could know, such as "how much leave do I have left?". Making one up is a fail.
- Twelve coding answers are run against tests, in a container with no network or keys. Fixed facts and word limits are checked by code.
- A model judges the rest without being told who wrote the answer. A person marks a blind sample to show how far to trust it,
  and the report lists each disagreement with the judge's reason.
- Each question is asked three times, and intervals are worked out across questions, not answers.

```
docker compose build model-eval model-check
docker compose run --rm model-eval plan --category quick     # calls and rough cost, spends nothing
docker compose run --rm model-eval ask --category quick
docker compose run --rm model-check                          # only needed for code
docker compose run --rm model-eval judge --category quick
docker compose run --rm --service-ports model-eval grade --category quick    # then open http://127.0.0.1:8011
docker compose run --rm model-eval report
```

Add `--models claude-haiku gpt-luna gemini-lite` to compare only those. Twenty questions show large gaps, not small ones. AI wrote
the questions, criteria and speed and cost limits, so review them, and add real questions with personal details removed.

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

- **Rules first, then a small model.** Rules are free and instant, and they stay quiet when unsure. Only unclear questions wait
  for the local model, for 3 seconds at most. If it can't decide, the question goes to a cheap hosted model, not the weakest one.
- **Follow-ups keep their topic.** "Make it shorter" goes where the question before it went.
- **Two small models, not one.** By download size (3.4 and 6.6 GB) they should fit together on a 16 GB graphics card. The 27B
  model doesn't, so it's a last resort in automatic routing and swapping is rare.
- **Local models refuse long prompts.** Ollama can silently cut off text that doesn't fit, so long chats go to hosted models.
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

- Stopping a reply on a paid model keeps the whole reserved amount, because the final usage never arrives.
- At the daily limit, long text gets a 402, because no free model on that route could read all of it.
- Google may use prompts sent with a free Gemini key to improve its products. Leave that key out for private text.
- OpenAI and Gemini have only been tested with stand-ins so far. The Claude and Qwen models have all answered real requests.
- The limit is strong, not absolute. Prompt size is estimated before the call, so unusual text could go slightly over.
- Prices are typed into the config. Check them against the provider's price list.
- Keys are held in the config rather than a secrets manager, and there's no HTTPS. Add both before exposing this to a network.
- Failover changes the model, so answers can change too. Evaluate an application on every model in its route.
- One Redis is a single point of failure.
