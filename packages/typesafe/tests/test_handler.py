import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from launchdarkly_ai_server import SDKOptions, configure
from launchdarkly_ai_server.judge_scoring import FORMATTING_INSTRUCTIONS
from launchdarkly_ai_server.lifecycle import _reset_for_testing
from launchdarkly_ai_typesafe import create_typesafe_handler

CLASSIFIERS = [
    {
        "key": "tone",
        "eventKey": "$ld:ai:judge:jev:tone",
        "instructions": "Is the tone appropriate?",
        "type": "noul",
        "criteria": {"true": "Polite", "false": "Harmful"},
    },
    {
        "key": "accuracy",
        "eventKey": "$ld:ai:judge:jev:accuracy",
        "instructions": "How accurate is the response?",
        "type": "score",
        "criteria": ["Great", "Ok", "Bad"],
    },
]


def _client(response: object) -> MagicMock:
    client = MagicMock()
    client.system_one = AsyncMock(return_value=response)
    entered = MagicMock()
    entered.__aenter__ = AsyncMock(return_value=client)
    entered.__aexit__ = AsyncMock(return_value=None)
    factory = MagicMock(return_value=entered)
    return factory


@pytest.mark.asyncio
async def test_provides_for_typesafe_messages() -> None:
    handler = create_typesafe_handler()
    assert handler.provides_for == ("TypeSafe", "messages")
    assert handler.capture_content is True


@pytest.mark.asyncio
async def test_sends_labels_and_returns_one_score_per_label() -> None:
    response = SimpleNamespace(
        answers={
            "tone": SimpleNamespace(noul=0.25),
            "accuracy": SimpleNamespace(score=1),
        },
        usage=SimpleNamespace(input_tokens=100, output_tokens=20),
    )
    factory = _client(response)
    handler = create_typesafe_handler()
    with patch("launchdarkly_ai_typesafe.handler.AsyncTypeSafeClient", factory):
        result = await handler(
            {
                "model": {"name": "jev-latest"},
                "provider": {"name": "TypeSafe"},
                "messages": [],
                "classifiers": CLASSIFIERS,
            },
            "assistant output",
            None,
            {
                "input": "user question",
                "response_to_evaluate": "assistant output",
                "message_history": (
                    "user question\n\nassistant output\n\n" + FORMATTING_INSTRUCTIONS
                ),
            },
        )

    state = factory.return_value.__aenter__.return_value.system_one.await_args.kwargs
    request_state = state["state"]
    assert state["model"] == "jev-latest"
    tone = state["questions"]["tone"]
    assert tone.instructions == "Is the tone appropriate?"
    assert tone.criteria["true"] == "Polite"
    assert state["questions"]["accuracy"].criteria == ["Great", "Ok", "Bad"]
    assert "valid JSON format" not in str(request_state)
    assert request_state["input"] == "user question"
    assert request_state["output"] == "assistant output"
    assert json.loads(result["output"]) == {
        "kind": "typesafe",
        "results": [
            {
                "key": "tone",
                "eventKey": "$ld:ai:judge:jev:tone",
                "score": 0.25,
                "reason": "Harmful",
            },
            {
                "key": "accuracy",
                "eventKey": "$ld:ai:judge:jev:accuracy",
                "score": 0.5,
                "reason": "Ok",
            },
        ],
    }
    assert result["usage"] == {"input_tokens": 100, "output_tokens": 20}


@pytest.mark.asyncio
async def test_propagates_client_failure() -> None:
    factory = _client(SimpleNamespace())
    factory.return_value.__aenter__.return_value.system_one.side_effect = RuntimeError(
        "typesafe down"
    )
    handler = create_typesafe_handler()
    with (
        patch("launchdarkly_ai_typesafe.handler.AsyncTypeSafeClient", factory),
        pytest.raises(RuntimeError, match="typesafe down"),
    ):
        await handler(
            {
                "model": {"name": "jev"},
                "messages": [],
                "classifiers": CLASSIFIERS,
                "provider": {"name": "TypeSafe"},
                "instructions": "ignored",
            },
            "output",
        )


@pytest.mark.asyncio
async def test_configured_capture_default_applies_without_an_override() -> None:
    response = SimpleNamespace(
        answers={
            "tone": SimpleNamespace(noul=0.25),
            "accuracy": SimpleNamespace(score=1),
        }
    )
    _reset_for_testing()
    configure(options=SDKOptions(capture_content=True))
    try:
        handler = create_typesafe_handler()
        with (
            patch(
                "launchdarkly_ai_typesafe.handler.AsyncTypeSafeClient",
                _client(response),
            ),
            patch(
                "launchdarkly_ai_typesafe.handler.set_input_content_attributes"
            ) as capture_input,
        ):
            await handler(
                {
                    "model": {"name": "jev-latest"},
                    "provider": {"name": "TypeSafe"},
                    "messages": [],
                    "classifiers": CLASSIFIERS,
                },
                "assistant output",
            )
        capture_input.assert_called_once()
    finally:
        _reset_for_testing()


class _Span:
    def __init__(self, name: str) -> None:
        self.name = name
        self.attributes: dict[str, object] = {}
        self.statuses: list[object] = []
        self.ended = 0

    def set_attribute(self, key: str, value: object) -> None:
        self.attributes[key] = value

    def set_status(self, status: object, description: str | None = None) -> None:
        self.statuses.append(getattr(status, "status_code", status))

    def record_exception(self, error: BaseException) -> None:
        pass

    def add_event(self, *args: object, **kwargs: object) -> None:
        pass

    def end(self) -> None:
        self.ended += 1

    def get_span_context(self) -> MagicMock:
        return MagicMock()

    def is_recording(self) -> bool:
        return self.ended == 0


class _Tracer:
    def __init__(self) -> None:
        self.spans: list[_Span] = []

    def start_span(self, name: str, context: object = None) -> _Span:
        span = _Span(name)
        self.spans.append(span)
        return span


_CONFIG = {
    "model": {"name": "jev"},
    "provider": {"name": "TypeSafe"},
    "messages": [],
    "classifiers": CLASSIFIERS,
}


def _sink_variables() -> tuple[dict[str, object], dict[str, object]]:
    from launchdarkly_ai_server.utils import _SPENT_USAGE_KEY

    sink: dict[str, object] = {}
    return sink, {_SPENT_USAGE_KEY: sink}


@pytest.mark.asyncio
async def test_a_failure_carries_error_type_and_status_and_reports_nothing() -> None:
    from opentelemetry.trace import StatusCode

    class RateLimitError(Exception):
        status_code = 429

    factory = _client(SimpleNamespace())
    factory.return_value.__aenter__.return_value.system_one.side_effect = (
        RateLimitError("slow down")
    )
    tracer = _Tracer()
    sink, variables = _sink_variables()
    with (
        patch("launchdarkly_ai_typesafe.handler.AsyncTypeSafeClient", factory),
        patch("launchdarkly_ai_typesafe.handler._TRACER", tracer),
        pytest.raises(RateLimitError),
    ):
        await create_typesafe_handler()(_CONFIG, "output", None, variables)
    root = tracer.spans[0]
    assert root.attributes["error.type"] == "RateLimitError"
    assert root.attributes["http.response.status_code"] == 429
    assert StatusCode.ERROR in root.statuses
    assert sink == {}


@pytest.mark.asyncio
async def test_a_failure_after_the_call_returned_reports_what_it_spent() -> None:
    # The answers do not parse, after TypeSafe already billed the call.
    response = SimpleNamespace(
        answers=None, usage=SimpleNamespace(input_tokens=40, output_tokens=8)
    )
    tracer = _Tracer()
    sink, variables = _sink_variables()
    with (
        patch(
            "launchdarkly_ai_typesafe.handler.AsyncTypeSafeClient", _client(response)
        ),
        patch("launchdarkly_ai_typesafe.handler._TRACER", tracer),
        pytest.raises(ValueError) as raised,
    ):
        await create_typesafe_handler()(_CONFIG, "output", None, variables)
    assert sink["usage"] == {"input": 40, "output": 8, "total": 48}
    root = tracer.spans[0]
    assert root.attributes["gen_ai.usage.input_tokens"] == 40
    assert root.attributes["error.type"] == type(raised.value).__name__


@pytest.mark.asyncio
async def test_a_cancelled_call_is_a_cancelled_failure() -> None:
    import asyncio

    from opentelemetry.trace import StatusCode

    async def never_returns(**kwargs: object) -> object:
        await asyncio.sleep(3600)

    factory = _client(SimpleNamespace())
    factory.return_value.__aenter__.return_value.system_one.side_effect = never_returns
    tracer = _Tracer()
    sink, variables = _sink_variables()
    with (
        patch("launchdarkly_ai_typesafe.handler.AsyncTypeSafeClient", factory),
        patch("launchdarkly_ai_typesafe.handler._TRACER", tracer),
    ):
        task = asyncio.create_task(
            create_typesafe_handler()(_CONFIG, "output", None, variables)
        )
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    for span in tracer.spans:
        assert span.statuses == [StatusCode.ERROR]
        assert span.attributes["error.type"] == "cancelled"
        assert span.attributes["launchdarkly.run.cancelled"] is True
        assert span.ended == 1
    assert sink == {}
