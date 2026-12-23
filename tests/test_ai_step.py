"""The AI step with a fake HTTP session: no network and no waiting."""
import json

import pytest
import requests

from expense_pipeline.extract import Extractor, UnreliableAnswer
from expense_pipeline.gemini import (
    MAX_ATTEMPTS,
    ConfigurationError,
    GeminiClient,
    RateLimiter,
    ServiceUnavailable,
)
from expense_pipeline.ingest import load_claims, load_document
from expense_pipeline.pipeline import run
from helpers import POLICY, ROOT, claim, facts, item


class FakeTime:
    def __init__(self):
        self.now = 0.0

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def reply(status=200, body=None):
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(body or {}).encode()
    return response


def answer(extraction):
    text = extraction if isinstance(extraction, str) else extraction.model_dump_json()
    return reply(body={"candidates": [{"content": {"parts": [{"text": text}]}}]})


def error(status, message="busy", **detail):
    return reply(status, {"error": {"message": message, "details": [detail]}})


def make_client(replies, thinking_level=""):
    """A client that gets the given replies one after another. The last one repeats."""
    time, sent = FakeTime(), []
    limiter = RateLimiter(60_000, time.clock, time.sleep)
    client = GeminiClient("key", "model", limiter, thinking_level, sleep=time.sleep)

    def post(url, json, timeout):
        sent.append(json)
        current = replies[min(len(sent), len(replies)) - 1]
        if isinstance(current, Exception):
            raise current
        return current

    client._session.post = post
    return client, sent, time


GOOD = facts(item(6))
DOCUMENT = load_document(ROOT / "data" / "documents" / "document_289.pdf")  # total 6.00


def test_rate_limiter_spaces_requests():
    time = FakeTime()
    limiter = RateLimiter(12, time.clock, time.sleep)
    for _ in range(4):
        limiter.wait()
    assert time.now == pytest.approx(15)  # 12 per minute means 5 s between requests


def test_temporary_errors_are_retried():
    replies = [error(503), requests.ConnectionError(), answer(GOOD)]
    client, sent, _ = make_client(replies)
    assert client.generate("", [], {}).text
    assert len(sent) == 3


def test_server_delay_is_respected():
    client, _, time = make_client([error(429, retryDelay="37s"), answer(GOOD)])
    client.generate("", [], {})
    assert time.now >= 37


def test_gives_up_after_the_last_attempt():
    client, sent, _ = make_client([error(503)])
    with pytest.raises(ServiceUnavailable):
        client.generate("", [], {})
    assert len(sent) == MAX_ATTEMPTS


def test_wrong_key_stops_immediately():
    client, sent, _ = make_client([error(400, "API key not valid")])
    with pytest.raises(ConfigurationError):
        client.generate("", [], {})
    assert len(sent) == 1


def test_older_model_without_thinking_level_still_works():
    replies = [error(400, "Thinking level is not supported for this model."), answer(GOOD)]
    client, sent, _ = make_client(replies, thinking_level="MEDIUM")
    client.generate("", [], {})
    assert "thinkingConfig" in sent[0]["generationConfig"]
    assert "thinkingConfig" not in sent[1]["generationConfig"]


def test_invalid_answers_are_sent_back_for_correction():
    wrong_total = facts(item(7))
    client, sent, _ = make_client([answer("{broken"), answer(wrong_total), answer(GOOD)])
    result, _ = Extractor(client, POLICY, None).extract(claim(6), DOCUMENT)
    assert result == GOOD
    assert "TOTAL 6.00" in sent[2]["contents"][-1]["parts"][0]["text"]


def test_answer_that_never_matches_the_document_is_not_trusted():
    client, _, _ = make_client([answer(facts(item(7)))])
    with pytest.raises(UnreliableAnswer):
        Extractor(client, POLICY, None).extract(claim(6), DOCUMENT)


def test_cache_saves_requests(tmp_path):
    client, sent, _ = make_client([answer(GOOD)])
    for _ in range(2):
        Extractor(client, POLICY, tmp_path).extract(claim(6), DOCUMENT)
    assert len(sent) == 1


def test_failures_never_lose_a_claim(tmp_path):
    claims = [
        claim(6, claim_id="1", document="document_289.pdf"),
        claim(6, claim_id="2", document="missing.pdf"),
        claim(12, claim_id="3", document="document_156.pdf"),
        claim(12, claim_id="4", document="document_197.pdf"),
    ]
    daily = error(429, "quota", violations=[{"quotaId": "GenerateRequestsPerDayPerProject"}])
    client, sent, _ = make_client([answer(GOOD), daily])
    results, audit = run(
        claims, ROOT / "data" / "documents", POLICY, Extractor(client, POLICY, tmp_path)
    )
    assert [r.decision for r in results] == ["APPROVED"] + ["MANUAL_REVIEW"] * 3
    assert "could not be opened" in results[1].reasoning
    assert "daily limit" in results[2].reasoning
    assert len(sent) == 2  # nothing is sent once the daily quota is gone
    assert audit[0]["ai_facts"] and audit[1]["ai_facts"] is None


def test_every_assignment_document_has_a_readable_total():
    for row in load_claims(ROOT / "data" / "claims.csv"):
        document = load_document(ROOT / "data" / "documents" / row.document)
        assert document.printed_total is not None, row.document
