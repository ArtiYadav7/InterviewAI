import re
from collections import deque
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic, sleep


WINDOW_SECONDS = 60
DEFAULT_TPM = 8_000
OUTPUT_ESTIMATES = {"Resume parser": 1_200, "Skill analyzer": 1_200, "JD analyzer": 800, "Critic": 1_500}


def integer(value, default=None):
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if number >= 0 else default


def reset_seconds(header):
    if header:
        milliseconds = re.fullmatch(r"(\d+(?:\.\d+)?)ms", header)
        if milliseconds:
            return min(WINDOW_SECONDS, float(milliseconds[1]) / 1000)
        duration = re.fullmatch(r"(?:(\d+)m)?(\d+(?:\.\d+)?)s", header)
        if duration:
            return min(WINDOW_SECONDS, 60 * int(duration[1] or 0) + float(duration[2]))
    return WINDOW_SECONDS


@dataclass
class ModelUsage:
    samples: deque = field(default_factory=deque)
    remaining: int | None = None
    provider_limit: int | None = None
    reset_at: float = 0


class GroqPacer:
    """Space outgoing requests in one process using observed token usage."""

    def __init__(self, clock=monotonic, wait=sleep):
        self.clock = clock
        self.wait = wait
        self.lock = Lock()
        self.models = {}

    def send(self, model, limit, estimate, post):
        if limit <= 0:
            return post()

        with self.lock:
            usage = self.models.setdefault(model, ModelUsage())
            now = self.clock()
            while usage.samples and usage.samples[0][0] + WINDOW_SECONDS <= now:
                usage.samples.popleft()
            ceiling = min(limit, usage.provider_limit or limit)
            needed = min(ceiling, estimate)
            delay = 0.0
            fresh_hint = usage.remaining is not None and usage.reset_at > now
            if not fresh_hint or usage.provider_limit is None or limit < usage.provider_limit:
                used = sum(tokens for _, tokens in usage.samples)
                for timestamp, tokens in usage.samples:
                    if used + needed <= ceiling:
                        break
                    used -= tokens
                    delay = timestamp + WINDOW_SECONDS - now
            if fresh_hint and usage.remaining < needed:
                delay = max(delay, usage.reset_at - now)
            if delay > 0:
                self.wait(delay)

            response = post()
            if 200 <= response.status_code < 300:
                now = self.clock()
                try:
                    reported = response.json().get("usage", {}).get("total_tokens")
                except (ValueError, AttributeError):
                    reported = None
                usage.samples.append((now, integer(reported, estimate)))
                usage.remaining = integer(response.headers.get("X-RateLimit-Remaining-Tokens"))
                usage.provider_limit = integer(response.headers.get("X-RateLimit-Limit-Tokens"))
                usage.reset_at = now + reset_seconds(response.headers.get("X-RateLimit-Reset-Tokens"))
            return response
