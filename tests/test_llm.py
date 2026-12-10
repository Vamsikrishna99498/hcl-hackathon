"""LLM wrapper: JSON parsing, repair retry, transient retries, images. No network."""

from types import SimpleNamespace

import groq
import httpx
import pytest
from pydantic import BaseModel

from researchiq.errors import LLMBadOutput, LLMUnavailable
from researchiq.query import llm

REQ = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


class Out(BaseModel):
    answer: str
    score: int


class FakeClient:
    """Returns queued replies; an Exception in the queue is raised instead."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=item))])


@pytest.fixture
def fake(monkeypatch):
    def install(*replies):
        client = FakeClient(replies)
        monkeypatch.setattr(llm, "_client", lambda: client)
        monkeypatch.setattr(llm.time, "sleep", lambda s: None)
        return client

    return install


def test_valid_json(fake) -> None:
    client = fake('{"answer": "yes", "score": 2}')
    out = llm.complete_json("sys", "user", Out)
    assert out == Out(answer="yes", score=2)
    call = client.calls[0]
    assert call["response_format"] == {"type": "json_object"}
    assert call["temperature"] == 0
    assert "JSON Schema" in call["messages"][0]["content"]
    assert call["messages"][1] == {"role": "user", "content": "user"}


def test_code_fences_and_prose_are_stripped(fake) -> None:
    fake('```json\n{"answer": "a", "score": 1}\n```')
    assert llm.complete_json("s", "u", Out).score == 1


def test_repair_retry(fake) -> None:
    client = fake('{"answer": "a"}', '{"answer": "a", "score": 3}')
    assert llm.complete_json("s", "u", Out).score == 3
    repair_msgs = client.calls[1]["messages"]
    assert repair_msgs[-2]["role"] == "assistant"
    assert "score" in repair_msgs[-1]["content"]


def test_bad_output_after_repair(fake) -> None:
    fake("not json", '{"answer": 1}')
    with pytest.raises(LLMBadOutput):
        llm.complete_json("s", "u", Out)


def test_transient_errors_retried(fake) -> None:
    client = fake(groq.APIConnectionError(request=REQ), groq.APITimeoutError(request=REQ), '{"answer": "a", "score": 1}')
    assert llm.complete_json("s", "u", Out).answer == "a"
    assert len(client.calls) == 3


def test_gives_up_after_two_retries(fake) -> None:
    client = fake(*[groq.APIConnectionError(request=REQ)] * 3)
    with pytest.raises(LLMUnavailable):
        llm.complete_json("s", "u", Out)
    assert len(client.calls) == 3


def test_auth_error_not_retried(fake) -> None:
    err = groq.AuthenticationError("bad key", response=httpx.Response(401, request=REQ), body=None)
    client = fake(err)
    with pytest.raises(LLMUnavailable):
        llm.complete_json("s", "u", Out)
    assert len(client.calls) == 1


def test_groq_json_validate_failed_goes_to_repair(fake) -> None:
    err = groq.BadRequestError(
        "json", response=httpx.Response(400, request=REQ), body={"error": {"code": "json_validate_failed"}}
    )
    client = fake(err, '{"answer": "a", "score": 1}')
    assert llm.complete_json("s", "u", Out).score == 1
    assert len(client.calls) == 2


def test_images_sent_as_data_urls(fake, tmp_path) -> None:
    img = tmp_path / "fig.png"
    img.write_bytes(b"\x89PNG fake")
    client = fake('{"answer": "a", "score": 1}')
    llm.complete_json("s", "describe", Out, images=[str(img)])
    content = client.calls[0]["messages"][1]["content"]
    assert content[0] == {"type": "text", "text": "describe"}
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_rejects_non_image_file(fake, tmp_path) -> None:
    bad = tmp_path / "x.txt"
    bad.write_text("hi")
    fake('{"answer": "a", "score": 1}')
    with pytest.raises(LLMBadOutput):
        llm.complete_json("s", "u", Out, images=[str(bad)])


def test_missing_key_is_unavailable(monkeypatch) -> None:
    llm._client.cache_clear()
    monkeypatch.setattr(llm, "settings", llm.settings.__class__(LLM_API_KEY="", LLM_PROVIDER="groq", LLM_MODEL="m"))
    with pytest.raises(LLMUnavailable):
        llm._client()
    llm._client.cache_clear()
