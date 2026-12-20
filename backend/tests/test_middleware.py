import asyncio

import pytest

from app.core.config import (
    MAX_REQUEST_BODY_BYTES,
    MAX_UPLOAD_BYTES,
    MULTIPART_OVERHEAD_BYTES,
)
from app.middleware import (
    RequestBodyLimitMiddleware,
    _RequestBodyTooLarge,
)


def _scope(
    *,
    method="POST",
    path="/api/analyze",
    headers=None,
    scope_type="http",
):
    return {
        "type": scope_type,
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": headers or [],
        "server": ("testserver", 80),
        "client": ("testclient", 12345),
    }


def _request_messages(*chunks):
    messages = []

    for index, chunk in enumerate(chunks):
        messages.append(
            {
                "type": "http.request",
                "body": chunk,
                "more_body": index < len(chunks) - 1,
            }
        )

    if not messages:
        messages.append(
            {
                "type": "http.request",
                "body": b"",
                "more_body": False,
            }
        )

    return messages


def _run_middleware(
    middleware,
    scope,
    messages,
    *,
    downstream=None,
):
    async def run():
        receive_calls = 0
        sent_messages = []
        remaining = iter(messages)

        async def receive():
            nonlocal receive_calls
            receive_calls += 1

            try:
                return next(remaining)
            except StopIteration:
                return {"type": "http.disconnect"}

        async def send(message):
            sent_messages.append(message)

        async def default_downstream(scope, receive, send):
            while True:
                message = await receive()

                if (
                    message["type"] == "http.request"
                    and not message.get("more_body", False)
                ):
                    break

            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [],
                }
            )
            await send(
                {
                    "type": "http.response.body",
                    "body": b"ok",
                    "more_body": False,
                }
            )

        app = downstream or default_downstream

        await middleware(scope, receive, send)

        return {
            "receive_calls": receive_calls,
            "sent_messages": sent_messages,
        }

    return asyncio.run(run())


def _response_status(result):
    starts = [
        message
        for message in result["sent_messages"]
        if message["type"] == "http.response.start"
    ]

    assert len(starts) == 1
    return starts[0]["status"]


def _response_body(result):
    bodies = [
        message.get("body", b"")
        for message in result["sent_messages"]
        if message["type"] == "http.response.body"
    ]

    return b"".join(bodies)


def test_declared_oversized_content_length_rejected_before_downstream():
    downstream_calls = 0

    async def downstream(scope, receive, send):
        nonlocal downstream_calls
        downstream_calls += 1

    middleware = RequestBodyLimitMiddleware(
        downstream,
        max_bytes=10,
    )

    result = _run_middleware(
        middleware,
        _scope(
            headers=[(b"content-length", b"11")],
        ),
        _request_messages(b"x" * 11),
    )

    assert downstream_calls == 0
    assert result["receive_calls"] == 0
    assert _response_status(result) == 413
    assert b"10 byte limit" in _response_body(result)


def test_chunked_request_overflow_rejected_without_content_length():
    middleware = RequestBodyLimitMiddleware(
        _consume_request_app,
        max_bytes=10,
    )

    result = _run_middleware(
        middleware,
        _scope(),
        _request_messages(b"x" * 6, b"y" * 5),
    )

    assert _response_status(result) == 413
    assert b"10 byte limit" in _response_body(result)


def test_understated_content_length_cannot_bypass_streaming_limit():
    middleware = RequestBodyLimitMiddleware(
        _consume_request_app,
        max_bytes=10,
    )

    result = _run_middleware(
        middleware,
        _scope(
            headers=[(b"content-length", b"5")],
        ),
        _request_messages(b"x" * 6, b"y" * 5),
    )

    assert _response_status(result) == 413


def test_exact_request_body_limit_is_accepted():
    middleware = RequestBodyLimitMiddleware(
        _consume_request_app,
        max_bytes=10,
    )

    result = _run_middleware(
        middleware,
        _scope(
            headers=[(b"content-length", b"10")],
        ),
        _request_messages(b"x" * 4, b"y" * 6),
    )

    assert _response_status(result) == 200
    assert _response_body(result) == b"ok"


def test_duplicate_content_length_headers_are_rejected_before_reading():
    middleware = RequestBodyLimitMiddleware(
        _consume_request_app,
        max_bytes=10,
    )

    result = _run_middleware(
        middleware,
        _scope(
            headers=[
                (b"content-length", b"5"),
                (b"content-length", b"5"),
            ],
        ),
        _request_messages(b"x" * 11),
    )

    assert _response_status(result) == 400
    assert result["receive_calls"] == 0


def test_unrelated_path_bypasses_request_body_limit():
    middleware = RequestBodyLimitMiddleware(
        _consume_request_app,
        max_bytes=10,
    )

    result = _run_middleware(
        middleware,
        _scope(path="/health"),
        _request_messages(b"x" * 100),
    )

    assert _response_status(result) == 200


def test_non_post_request_bypasses_request_body_limit():
    middleware = RequestBodyLimitMiddleware(
        _consume_request_app,
        max_bytes=10,
    )

    result = _run_middleware(
        middleware,
        _scope(method="PUT"),
        _request_messages(b"x" * 100),
    )

    assert _response_status(result) == 200


def test_non_http_scope_bypasses_request_body_limit():
    downstream_calls = 0

    async def downstream(scope, receive, send):
        nonlocal downstream_calls
        downstream_calls += 1

    middleware = RequestBodyLimitMiddleware(
        downstream,
        max_bytes=10,
    )

    result = _run_middleware(
        middleware,
        _scope(scope_type="lifespan"),
        [],
    )

    assert downstream_calls == 1
    assert result["sent_messages"] == []


def test_negative_limit_is_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        RequestBodyLimitMiddleware(
            _consume_request_app,
            max_bytes=-1,
        )


def test_overflow_after_response_started_is_not_replaced_by_second_response():
    async def downstream(scope, receive, send):
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [],
            }
        )

        await receive()

    middleware = RequestBodyLimitMiddleware(
        downstream,
        max_bytes=10,
    )

    with pytest.raises(_RequestBodyTooLarge):
        _run_middleware(
            middleware,
            _scope(),
            _request_messages(b"x" * 11),
        )


def test_request_body_limit_includes_configured_multipart_overhead():
    assert MULTIPART_OVERHEAD_BYTES == 64 * 1024
    assert MAX_REQUEST_BODY_BYTES == (
        MAX_UPLOAD_BYTES + MULTIPART_OVERHEAD_BYTES
    )


@pytest.mark.parametrize(
    "content_length, status, receive_calls",
    [(b"abc", 400, 0), (b"-1", 400, 0), (b"0", 413, 1)],
)
def test_declared_length_validation_and_actual_body_limit(content_length, status, receive_calls):
    middleware = RequestBodyLimitMiddleware(
        _consume_request_app,
        max_bytes=10,
    )

    result = _run_middleware(
        middleware,
        _scope(headers=[(b"content-length", content_length)]),
        _request_messages(b"x" * 11),
    )

    assert _response_status(result) == status
    assert result["receive_calls"] == receive_calls


async def _consume_request_app(scope, receive, send):
    while True:
        message = await receive()

        if (
            message["type"] == "http.request"
            and not message.get("more_body", False)
        ):
            break

    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [],
        }
    )
    await send(
        {
            "type": "http.response.body",
            "body": b"ok",
            "more_body": False,
        }
    )
