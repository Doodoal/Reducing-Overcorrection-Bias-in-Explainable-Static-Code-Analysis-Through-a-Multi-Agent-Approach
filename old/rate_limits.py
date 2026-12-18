"""
Rate-limit handling shared by all the workers of a batch.

Provider rate limits apply to the whole API key, not to one evaluation, so
they are handled for the whole batch at once:

- When a request is rate limited, every worker pauses until the cooldown
  ends: at least the delay the provider asks for, growing exponentially when
  rate limits keep coming. Requests already in flight that fail during the
  pause belong to the same episode and do not extend it.
- Each episode also halves the number of evaluations allowed to run at the
  same time. It grows back by one after a few successes in a row.
- A daily quota (named in the provider's error) cannot be waited out within
  a run, and neither can many episodes in a row without any success: the
  guard then stops the batch with RateLimitExhausted.
"""
import os
import random
import re
import threading
import time
from contextlib import contextmanager

RATE_LIMIT_BASE_DELAY = float(os.getenv("RATE_LIMIT_BASE_DELAY", 10))  # Seconds
RATE_LIMIT_MAX_DELAY = float(os.getenv("RATE_LIMIT_MAX_DELAY", 180))  # Seconds
# Rate-limit episodes in a row, with no successful evaluation in between,
# after which the limit is assumed to be a daily one and the batch stops.
RATE_LIMIT_MAX_EPISODES = int(os.getenv("RATE_LIMIT_MAX_EPISODES", 8))
# Successful evaluations in a row before allowing one more concurrent one.
RATE_LIMIT_RECOVERY_SUCCESSES = int(os.getenv("RATE_LIMIT_RECOVERY_SUCCESSES", 5))

_RATE_LIMIT_TERMS = (
    "rate limit", "ratelimit", "too many requests", "resource exhausted",
    "resource_exhausted", "quota exceeded", "quota_exceeded", "429",
)


class RateLimitExhausted(RuntimeError):
    """The provider keeps refusing requests (e.g. daily quota reached)."""


def is_rate_limit_error(error) -> bool:
    if getattr(error, "status_code", None) == 429 or getattr(error, "code", None) == 429:
        return True
    message = str(error).lower()
    return any(term in message for term in _RATE_LIMIT_TERMS)


def violated_quota(error) -> str | None:
    """Name of the quota the provider says was exceeded, if it says so."""
    match = re.search(r"quotaId['\"]?\s*[:=]\s*['\"]([^'\"]+)", str(error))
    return match.group(1) if match else None


def is_daily_quota_error(error) -> bool:
    quota = (violated_quota(error) or "").lower()
    message = str(error).lower()
    return "perday" in quota or "per day" in message or "daily" in message


def suggested_delay(error) -> float | None:
    """Delay the provider asks for: Retry-After header or 'retry in 50.3s'."""
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None) or {}
    try:
        if headers.get("Retry-After") is not None:
            return max(0.0, float(headers["Retry-After"]))
    except (TypeError, ValueError, AttributeError):
        pass

    message = str(error)
    for pattern in (r"retry in\s+([\d.]+)\s*s", r"retryDelay['\"]?\s*[:=]\s*['\"]([\d.]+)s"):
        match = re.search(pattern, message, re.IGNORECASE)
        if match:
            return float(match.group(1))
    return None


def short_error(error, limit: int = 140) -> str:
    """One-line description of an error, for console output."""
    if is_rate_limit_error(error):
        details = [violated_quota(error) or "429"]
        delay = suggested_delay(error)
        if delay is not None:
            details.append(f"retry in {delay:.0f}s")
        return f"rate limit ({', '.join(details)})"

    text = " ".join(str(error).split())
    # Drop the raw JSON body that API errors append, e.g. "503 UNAVAILABLE. {...}".
    text = re.split(r"\s[{\[]['\"]", text, maxsplit=1)[0]
    return text if len(text) <= limit else text[:limit - 3] + "..."


class RateLimitGuard:
    """Coordinates the workers of one batch around rate limits (see module doc)."""

    def __init__(self, max_concurrency: int):
        self.max_concurrency = max(1, max_concurrency)
        self.concurrency = self.max_concurrency
        self._condition = threading.Condition()
        self._active = 0
        self._cooldown_until = 0.0
        self._episodes = 0  # rate-limit episodes since the last success
        self._successes = 0  # successes since the last concurrency change
        # Concurrency at which the last rate limit happened. Growing back to
        # it takes longer, to avoid bouncing between pausing and recovering.
        self._ceiling = None
        self.stop_reason = None

    @property
    def stopped(self) -> bool:
        return self.stop_reason is not None

    @contextmanager
    def slot(self):
        """Wait for the cooldown and a free slot, then run one evaluation."""
        with self._condition:
            while True:
                if self.stopped:
                    raise RateLimitExhausted(self.stop_reason)
                remaining = self._cooldown_until - time.monotonic()
                if remaining > 0:
                    self._condition.wait(remaining)
                elif self._active >= self.concurrency:
                    self._condition.wait(1.0)
                else:
                    self._active += 1
                    break
        try:
            yield
        finally:
            with self._condition:
                self._active -= 1
                self._condition.notify_all()

    def record_success(self):
        with self._condition:
            self._episodes = 0
            self._successes += 1
            near_ceiling = self._ceiling is not None and self.concurrency + 1 >= self._ceiling
            needed = RATE_LIMIT_RECOVERY_SUCCESSES * (4 if near_ceiling else 1)
            if self.concurrency < self.max_concurrency and self._successes >= needed:
                self.concurrency += 1
                self._successes = 0
                if near_ceiling:
                    self._ceiling = None  # sustained: the limit may have been a burst
                print(f"[RATE LIMIT] Recovering: up to {self.concurrency} evaluations at a time")
                self._condition.notify_all()

    def record_rate_limit(self, error):
        with self._condition:
            self._successes = 0
            now = time.monotonic()

            if is_daily_quota_error(error):
                self._stop(f"daily quota reached ({short_error(error)})")
                return

            if now < self._cooldown_until:
                return  # same episode: a request sent before the pause began

            self._episodes += 1
            if self._episodes > RATE_LIMIT_MAX_EPISODES:
                self._stop(
                    f"{RATE_LIMIT_MAX_EPISODES} rate-limit pauses in a row without a single "
                    f"success; the quota is probably a daily one ({short_error(error)})"
                )
                return

            backoff = min(
                RATE_LIMIT_BASE_DELAY * 2 ** (self._episodes - 1),
                RATE_LIMIT_MAX_DELAY
            )
            delay = max(backoff, suggested_delay(error) or 0) * random.uniform(1.0, 1.15)
            self._cooldown_until = now + delay
            self._ceiling = self.concurrency
            self.concurrency = max(1, self.concurrency // 2)
            print(
                f"[RATE LIMIT] Pausing all workers for {delay:.0f}s, then up to "
                f"{self.concurrency} evaluation(s) at a time "
                f"(pause {self._episodes}/{RATE_LIMIT_MAX_EPISODES}) | {short_error(error)}"
            )
            self._condition.notify_all()

    def _stop(self, reason: str):
        if not self.stopped:
            self.stop_reason = reason
            print(f"[RATE LIMIT] Stopping the batch: {reason}")
        self._condition.notify_all()
