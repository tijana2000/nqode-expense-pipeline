"""Gemini REST client: rate limiting, retries and error handling. Knows nothing about expenses."""
from __future__ import annotations

import logging
import random
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import requests

log = logging.getLogger(__name__)

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
TEMPORARY_STATUS = {408, 429, 500, 502, 503, 504}
MAX_ATTEMPTS = 7
MAX_BACKOFF_SECONDS = 60.0


class ConfigurationError(Exception):
    """Wrong key, model or request. Repeating the call cannot help, so the run stops."""


class ServiceUnavailable(Exception):
    """The API kept failing after all retries."""


class DailyQuotaExceeded(ServiceUnavailable):
    """The daily limit is used up, so waiting a minute does not help."""


class RateLimiter:
    """Spaces out requests evenly so that the per-minute limit is never reached."""

    def __init__(
        self,
        requests_per_minute: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._interval = 60.0 / requests_per_minute
        self._clock = clock
        self._sleep = sleep
        self._next_start = clock()

    def wait(self) -> None:
        delay = self._next_start - self._clock()
        if delay > 0:
            self._sleep(delay)
        self._next_start = self._clock() + self._interval


@dataclass(frozen=True)
class Answer:
    text: str
    model_version: str


class GeminiClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        rate_limiter: RateLimiter,
        thinking_level: str = "",
        base_url: str = BASE_URL,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model
        self.thinking_level = thinking_level
        self._url = f"{base_url}/models/{model}:generateContent"
        self._limiter = rate_limiter
        self._sleep = sleep
        self._use_thinking = bool(thinking_level)
        self._use_legacy_schema = False
        self._session = requests.Session()
        # The key travels in a header, so it cannot leak through logged URLs.
        self._session.headers["x-goog-api-key"] = api_key

    def generate(self, system: str, turns: List[Dict[str, str]], schema: Dict[str, Any]) -> Answer:
        """Send one request. Temporary errors are retried, permanent ones raise an exception."""
        problem = ""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self._limiter.wait()  # retries count against the limit too
            server_delay = 0.0
            try:
                response = self._session.post(
                    self._url, json=self._payload(system, turns, schema), timeout=90
                )
                if response.ok:
                    return _read_answer(response.json())
                error = _read_error(response)
                problem = f"HTTP {response.status_code}: {error['message']}"
                if response.status_code == 429 and error["daily"]:
                    raise DailyQuotaExceeded(problem)
                if response.status_code == 400 and self._simplify_request(error["message"]):
                    continue
                if response.status_code not in TEMPORARY_STATUS:
                    raise ConfigurationError(problem)
                server_delay = error["retry_after"]
            except requests.RequestException as error:  # no connection, timeout, broken body
                problem = type(error).__name__

            if attempt < MAX_ATTEMPTS:
                backoff = min(MAX_BACKOFF_SECONDS, 2.0**attempt)
                delay = max(server_delay, backoff) + random.uniform(0, 1)
                log.warning("  temporary error (%s), retrying in %.0f s", problem[:120], delay)
                self._sleep(delay)
        raise ServiceUnavailable(problem)

    def _payload(
        self, system: str, turns: List[Dict[str, str]], schema: Dict[str, Any]
    ) -> Dict[str, Any]:
        config: Dict[str, Any]
        if self._use_legacy_schema:
            config = {"responseMimeType": "application/json", "responseJsonSchema": schema}
        else:
            text_format = {"mimeType": "application/json", "schema": schema}
            config = {"responseFormat": {"text": text_format}}
        if self._use_thinking:
            config["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
        return {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [
                {"role": turn["role"], "parts": [{"text": turn["text"]}]} for turn in turns
            ],
            "generationConfig": config,
        }

    def _simplify_request(self, message: str) -> bool:
        """Older models reject newer options. Drop the rejected one and report if that helped."""
        text = message.lower().replace("_", "")
        if self._use_thinking and "thinking" in text:
            self._use_thinking = False
            return True
        if not self._use_legacy_schema and "responseformat" in text:
            self._use_legacy_schema = True
            return True
        return False


def _read_answer(body: Dict[str, Any]) -> Answer:
    # A blocked or empty answer becomes empty text, which then fails validation.
    candidates = body.get("candidates") or [{}]
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
    return Answer(text=text, model_version=body.get("modelVersion", ""))


def _read_error(response: requests.Response) -> Dict[str, Any]:
    message = response.reason or ""
    retry_after = _seconds(response.headers.get("Retry-After"))
    daily = False
    try:
        error = response.json()["error"]
        message = error.get("message", message)
        for detail in error.get("details", []):
            if "retryDelay" in detail:
                retry_after = max(retry_after, _seconds(detail["retryDelay"]))
            for violation in detail.get("violations", []):
                daily = daily or "PerDay" in violation.get("quotaId", "")
    except (ValueError, KeyError, TypeError, AttributeError):
        pass  # not a JSON error body, for example a proxy page
    return {"message": message, "retry_after": retry_after, "daily": daily}


def _seconds(value: Optional[str]) -> float:
    match = re.fullmatch(r"(\d+(?:\.\d+)?)s?", value or "")
    return float(match.group(1)) if match else 0.0
