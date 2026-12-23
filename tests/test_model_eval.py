import json
import threading
import urllib.error
import urllib.request

import pytest

import model_eval as m
from gateway.providers import ProviderError
from quality_eval import Gateway  # noqa: F401  (used by the served fixture)
from test_quality import served  # noqa: F401

CFG, QUESTIONS = m.load_criteria(), m.load_questions()
BY_ID = {q["id"]: q for q in QUESTIONS}
INFO = {"providers": {"free": {"price_in": 0, "price_out": 0}, "large": {"price_in": 2, "price_out": 8}}, "types": {"quick": {"chain": ["free", "large"]}}}


def data():
    return {"models": {}, "answers": {}}


@pytest.mark.parametrize("q", QUESTIONS, ids=lambda q: q["id"])
def test_every_question_is_usable(q):
    assert q["category"] in CFG["categories"] and (q.get("must") or q.get("reference"))
    if "reference" in q:  # the model answer must pass its own checks, or the check is wrong
        assert not m.failed_checks(q, q["reference"])
    if "test" in q:
        assert m.run_code(q, q["reference"])["ok"]
    if "document" in q:
        assert len(m.prompt(q).encode()) // 2 > 6000  # long enough for the gateway's long route


def test_ids_are_unique_and_criteria_match_the_gateway():
    assert len(BY_ID) == len(QUESTIONS)
    real = json.loads((m.HERE / "config.real.json").read_text(encoding="utf-8").replace("${", "$"))
    assert set(CFG["categories"]) == set(real["auto"]["types"]) and set(CFG["models"]) == set(real["providers"])


def test_wrong_or_hostile_code_fails():
    q = BY_ID["code-05"]
    assert not m.run_code(q, "```python\ndef dedupe_emails(e):\n    return e\n```")["ok"]
    assert not m.run_code(q, "```python\nimport sys\nsys.exit(0)\ndef dedupe_emails(e): pass\n```")["ok"]


def test_check_only_runs_in_the_sandbox(monkeypatch):
    monkeypatch.delenv("MODEL_EVAL_SANDBOX", raising=False)
    with pytest.raises(m.Stop, match="sandbox"):
        m.check(data(), lambda: None, QUESTIONS)


def test_numbers():
    assert m.numbers("It's €1,234,567.50, 12 and 4.2.") == [1234567.5, 12, 4.2]


@pytest.mark.parametrize("text,want", [
    ("1: right total, YES\n2: names a CFO, NO", [True, False]), ("**1**: fine - yes.\n2. bad: **NO**", [True, False]), ("1: YES", None), ("All good", None)])
def test_read_marks(text, want):
    assert m.read_marks(text, 2) == want


def test_ask_resumes_repeats_and_asks_again_if_the_question_changes(served):  # noqa: F811
    app, _, gw = served
    d, qs = data(), [dict(BY_ID["quick-01"])]
    info = {**INFO, "providers": gw.call("/v1/models")[0]["providers"]}

    def go():
        m.ask_all(gw, d, lambda: None, CFG, m.jobs(CFG, qs, info, None, 3), info)
    go()
    go()
    assert app.state.providers["free"].calls == app.state.providers["large"].calls == 3 and len(d["answers"]) == 6
    qs[0]["question"] = "Changed?"
    go()
    assert app.state.providers["large"].calls == 6 and len(d["answers"]) == 6


def test_timeout_is_a_failed_answer_but_an_outage_stops(served):  # noqa: F811
    app, _, gw = served
    app.state.providers["free"].fail = ProviderError("ReadTimeout", maybe_billed=True)
    assert m.ask(gw, "free", [{"role": "user", "content": "x"}], 10)["failed"] == "timed out"
    app.state.providers["free"].fail = ProviderError("ConnectError")
    with pytest.raises(m.Stop, match="ConnectError"):
        m.ask(gw, "free", [{"role": "user", "content": "x"}], 10)


def fill(d, right):
    """Two models: `right` gets everything right, the other fails its first required criterion."""
    for q in [q for q in QUESTIONS if q["category"] == "quick"]:
        for model in ("free", "large"):
            text = q.get("reference", "ok")
            a = {"question": q["id"], "category": "quick", "model": model, "stamp": m.stamp(CFG["system"], m.prompt(q)), "text": text, "seconds": 1, "tokens": [10, 10]}
            wanted = m.criteria_for(q, CFG)
            marks = [model == right or i > 0 for i in range(len(wanted))]
            a["judged"] = {"marks": marks, "stamp": m.stamp(a["stamp"], text, wanted, q.get("reference"))}
            d["answers"][f"{q['id']}|{model}|0"] = a
    d["models"], d["judge"] = INFO["providers"], "large"
    return d


def test_report_finds_the_better_model_and_drops_stale_marks(capsys):
    d = fill(data(), "large")
    m.report(d, CFG, QUESTIONS)
    assert "large is better" in capsys.readouterr().out
    d["answers"]["quick-01|free|0"]["text"] = "edited"
    m.report(d, CFG, QUESTIONS)
    out = capsys.readouterr().out
    assert "19 questions" in out and "1 answers aren't counted" in out


def test_a_failed_answer_scores_zero_and_ties_are_not_called(capsys):
    assert m.score({"failed": "timed out"}, BY_ID["quick-01"], CFG) == (0, 0)
    d = fill(data(), "large")
    for a in d["answers"].values():
        a["judged"]["marks"] = [True] * len(a["judged"]["marks"])
    m.report(d, CFG, QUESTIONS)
    assert "too close to call" in capsys.readouterr().out


def test_judge_skips_answers_it_cannot_mark():
    class Vague:
        calls = 0

        def call(self, path, body=None):
            if path == "/v1/usage":
                return {"daily_budget": 1, "spent_today": 0}, {}
            Vague.calls += 1
            assert "free" not in json.dumps(body["messages"])  # the judge isn't told who wrote the answer
            return {"choices": [{"message": {"content": "Looks fine"}}]}, {"X-Provider": "large"}
    q, d = BY_ID["quick-01"], data()
    d["answers"]["k"] = {"question": q["id"], "model": "free", "stamp": "s", "text": "answer"}
    m.judge(Vague(), d, lambda: None, CFG, [q], "large", INFO)
    assert Vague.calls == 2 and "judged" not in d["answers"]["k"]


def test_grading_is_blind_and_saved(monkeypatch):
    d, ready, made = fill(data(), "large"), threading.Event(), []

    class Server(m.HTTPServer):
        def __init__(self, address, handler):
            super().__init__(("127.0.0.1", 0), handler)
            made.append(self)
            ready.set()
    monkeypatch.setattr(m, "HTTPServer", Server)
    thread = threading.Thread(target=m.grade, args=(d, lambda: None, CFG, QUESTIONS, 6, 0))
    thread.start()
    ready.wait()
    url = f"http://127.0.0.1:{made[0].server_port}"
    shown = json.loads(urllib.request.urlopen(url + "/answers").read())
    assert len(shown) == 6 and not any({"model", "judged", "key"} & set(a) for a in shown)

    def post(marks):
        body = json.dumps({"id": shown[0]["id"], "marks": marks}).encode()
        return urllib.request.urlopen(urllib.request.Request(url + "/mark", body, {"Content-Type": "application/json"}))
    post([True] * len(shown[0]["criteria"]))
    with pytest.raises(urllib.error.HTTPError):
        post([True])
    made[0].shutdown()
    thread.join()
    made[0].server_close()
    assert sum("human" in a for a in d["answers"].values()) == 1


def test_report_lists_disagreements_without_naming_the_model(capsys):
    d = fill(data(), "large")
    q, a = BY_ID["quick-06"], d["answers"]["quick-06|free|0"]
    wanted = m.criteria_for(q, CFG)
    a["judged"]["notes"] = "**1**: claims a balance, NO\n2: fine, YES"
    a["human"] = {"marks": [True] * len(wanted), "stamp": m.stamp(a["stamp"], a["text"], wanted)}
    m.report(d, CFG, [q])
    out = capsys.readouterr().out.split("Where you and the judge disagreed")[1]
    assert wanted[0][0] in out and "Disagreed on 1 of 1" in out and wanted[1][0] not in out
    assert "You: yes. Judge: no. Judge's reason: claims a balance, NO" in out and "free" not in out
    a["human"]["stamp"] = "old"  # marks made before a criterion changed no longer count
    m.report(d, CFG, [q])
    assert "hasn't been checked against a person" in capsys.readouterr().out
