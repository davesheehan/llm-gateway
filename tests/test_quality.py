import json
import threading
import urllib.request

import pytest
import uvicorn

import quality_eval as q
from gateway.app import create_app
from test_gateway import config

QUESTIONS = [{"id": 1, "type": "quick", "question": "Who painted Guernica?"},
             {"id": 2, "type": "reasoning", "question": "Prove that the square root of 2 is irrational"}]


@pytest.fixture
def served():
    """A real gateway on a spare port, with mock models."""
    cfg = config(rate_per_second=1000, burst=1000)
    app = create_app(cfg)
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error"))
    thread = threading.Thread(target=server.run)
    thread.start()
    while not server.started:
        pass
    port = server.servers[0].sockets[0].getsockname()[1]
    yield app, cfg, q.Gateway(f"http://127.0.0.1:{port}", "dev-key")
    server.should_exit = True
    thread.join()


def test_collect_resumes_and_skips_same_model_pairs(served):
    app, _, gw = served
    data, large = {"pairs": {}}, app.state.providers["large"]
    q.collect(gw, data, lambda: None, QUESTIONS, "large")
    assert list(q.to_judge(data)) == ["1"] and large.calls == 2  # question 2 was routed to large, so it wasn't asked twice
    q.collect(gw, data, lambda: None, QUESTIONS, "large")
    assert large.calls == 2


def test_collect_stops_before_the_limit_or_a_backup_can_skew_it(served):
    app, cfg, gw = served
    cfg["daily_budget"]["a"] = 0.01
    with pytest.raises(q.Stop, match="limit"):
        q.collect(gw, {"pairs": {}}, lambda: None, QUESTIONS, "large")
    cfg["daily_budget"]["a"] = 1
    app.state.providers["free"].fail = q_error()
    data = {"pairs": {}}
    with pytest.raises(q.Stop, match="should have answered"):
        q.collect(gw, data, lambda: None, QUESTIONS, "large")
    assert "routed" not in data["pairs"]["1"]


def q_error():
    from gateway.providers import ProviderError
    return ProviderError("down")


def answer(text, provider):
    return {"text": text, "provider": provider, "type": "quick", "seconds": 1, "tokens": [100, 100], "cut": False}


def pairs(n=3):
    return {"prices": {"free": [0, 0], "large": [2, 8]},
            "pairs": {str(i): {"id": i, "type": "quick", "question": "?", "routed": answer("cheap", "free"), "best": answer("dear", "large")} for i in range(n)}}


def test_judging_is_blind_and_maps_votes_back(monkeypatch):
    data, ready = pairs(8), threading.Event()
    made = []

    class Server(q.HTTPServer):
        def __init__(self, address, handler):
            super().__init__(("127.0.0.1", 0), handler)
            made.append(self)
            ready.set()
    monkeypatch.setattr(q, "HTTPServer", Server)
    thread = threading.Thread(target=q.judge, args=(data, lambda: None, 0))
    thread.start()
    ready.wait()
    url = f"http://127.0.0.1:{made[0].server_port}"
    raw = urllib.request.urlopen(url + "/pairs").read().decode()
    assert "free" not in raw and "large" not in raw and "routed" not in raw
    shown = json.loads(raw)
    assert {p["a"] for p in shown} == {"cheap", "dear"}  # the cheap answer isn't always on the same side
    for p in shown:
        body = json.dumps({"id": p["id"], "vote": "a" if p["a"] == "cheap" else "b"}).encode()
        urllib.request.urlopen(urllib.request.Request(url + "/vote", body, {"Content-Type": "application/json"}))
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(urllib.request.Request(url + "/vote", b'{"id":"0","vote":"a"}', {"Content-Type": "text/plain"}))
    made[0].shutdown()
    thread.join()
    made[0].server_close()
    assert all(p["human"] == "routed" for p in data["pairs"].values())


def test_model_judge_that_always_says_a_counts_as_a_tie():
    class Biased:
        def ask(self, *args):
            return {"text": "Both are fine.\nA"}
    data = pairs(1)
    q.auto(Biased(), data, lambda: None, "x")
    assert data["pairs"]["0"]["model"] == "tie"


@pytest.mark.parametrize("text,want", [("A", "A"), ("A is longer.\n**B**", "B"), ("Same.\nTIE.", "TIE"), ("no idea", "TIE"), ("A is better than B", "TIE")])
def test_verdict(text, want):
    assert q.verdict(text) == want


def test_report(capsys):
    data = pairs(3)
    for i, v in enumerate(("routed", "both_good", "best")):
        data["pairs"][str(i)]["human"] = v
    q.report(data)
    out = capsys.readouterr().out
    assert "at least as good: 2 of 3" in out and "100% saved" in out
