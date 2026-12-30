import requests

import llm
from groq_pacing import GroqPacer


class FakeClock:
    def __init__(self):
        self.now = 100.0
        self.waits = []

    def clock(self):
        return self.now

    def wait(self, seconds):
        self.waits.append(seconds)
        self.now += seconds


def response(tokens, *, remaining=None, reset="7s", status=200):
    result = requests.Response()
    result.status_code = status
    result._content = f'{{"usage":{{"total_tokens":{tokens}}}}}'.encode()
    if remaining is not None:
        result.headers.update({
            "X-RateLimit-Limit-Tokens": "8000",
            "X-RateLimit-Remaining-Tokens": str(remaining),
            "X-RateLimit-Reset-Tokens": reset,
        })
    return result


def test_pacing_uses_fresh_provider_capacity_without_unnecessary_waits():
    clock = FakeClock()
    pacer = GroqPacer(clock.clock, clock.wait)
    pacer.send("model", 8000, 1200, lambda: response(7400, remaining=3500))
    pacer.send("model", 8000, 2000, lambda: response(1500))
    assert clock.waits == []


def test_pacing_waits_until_provider_token_reset():
    clock = FakeClock()
    pacer = GroqPacer(clock.clock, clock.wait)
    pacer.send("model", 8000, 1200, lambda: response(1000, remaining=900, reset="6.5s"))
    pacer.send("model", 8000, 2000, lambda: response(1500))
    assert clock.waits == [6.5]


def test_pacing_uses_reported_usage_and_model_scope_without_headers():
    clock = FakeClock()
    pacer = GroqPacer(clock.clock, clock.wait)
    pacer.send("first", 8000, 1000, lambda: response(7000))
    pacer.send("second", 8000, 2000, lambda: response(1000))
    assert clock.waits == []
    clock.now += 20
    pacer.send("first", 8000, 2000, lambda: response(1000))
    assert clock.waits == [40.0]


def test_lower_local_budget_still_applies_with_provider_headroom():
    clock = FakeClock()
    pacer = GroqPacer(clock.clock, clock.wait)
    pacer.send("model", 3000, 1000, lambda: response(2800, remaining=5100))
    pacer.send("model", 3000, 1000, lambda: response(1000))
    assert clock.waits == [60.0]


def test_pacing_does_not_retry_rate_limit():
    clock = FakeClock()
    pacer = GroqPacer(clock.clock, clock.wait)
    limited = response(0, status=429)
    limited.headers["Retry-After"] = "23"
    calls = []

    def post():
        calls.append(True)
        return limited

    assert pacer.send("model", 8000, 1000, post).headers["Retry-After"] == "23"
    assert calls == [True]
    assert clock.waits == []


def test_groq_pacing_configuration_reaches_sender(monkeypatch):
    calls = []

    class RecordedPacer:
        def send(self, model, limit, estimate, post):
            calls.append((model, limit, estimate))
            result = response(10)
            result._content = b'{"choices":[{"finish_reason":"stop","message":{"content":"{}"}}]}'
            return result

    monkeypatch.setattr(llm, "pacer", RecordedPacer())
    monkeypatch.setattr(llm, "load_dotenv", lambda: None)
    monkeypatch.setenv("GROQ_API_KEY", "synthetic-test-key")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.setenv("GROQ_PACING_TPM", "6500")
    monkeypatch.setenv("GROQ_PACING_ENABLED", "true")
    llm.call_llm("Return JSON", stage="JD analyzer")
    monkeypatch.setenv("GROQ_PACING_ENABLED", "false")
    llm.call_llm("Return JSON", stage="JD analyzer")
    assert [(model, limit) for model, limit, _ in calls] == [
        ("openai/gpt-oss-120b", 6500), ("openai/gpt-oss-120b", 0),
    ]
    assert calls[0][2] >= 800
