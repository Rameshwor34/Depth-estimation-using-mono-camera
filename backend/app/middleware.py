from collections.abc import Iterable

from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send


UPLOAD_PATHS = frozenset(
    {
        "/api/analyze",
        "/api/panorama/project",
        "/api/panorama/analyze",
    }
)


class _RequestBodyTooLarge(HTTPException):
    """Signal that the streamed HTTP request body exceeded its limit."""


class RequestBodyLimitMiddleware:
    """Enforce an HTTP request-body limit before multipart parsing."""

    def __init__(
        self,
        app: ASGIApp,
        max_bytes: int,
        paths: Iterable[str] = UPLOAD_PATHS,
    ) -> None:
        if max_bytes < 0:
            raise ValueError("max_bytes must be non-negative")

        self.app = app
        self.max_bytes = max_bytes
        self.paths = frozenset(paths)

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"] not in self.paths
        ):
            await self.app(scope, receive, send)
            return

        # Reject an obviously oversized request without invoking FastAPI
        # or allowing Starlette to begin multipart parsing.
        content_lengths = [
            value
            for name, value in scope.get("headers", [])
            if name.lower() == b"content-length"
        ]

        if content_lengths:
            value = content_lengths[0]
            try:
                if len(content_lengths) != 1 or not value.isdigit():
                    raise ValueError
                declared_length = int(value)
            except ValueError:
                await JSONResponse({"detail": "Invalid Content-Length."}, status_code=400)(
                    scope, receive, send
                )
                return

            if declared_length is not None and declared_length > self.max_bytes:
                await JSONResponse(
                    status_code=413,
                    content={
                        "detail": (
                            f"Request body exceeds the "
                            f"{self.max_bytes} byte limit."
                        )
                    },
                )(scope, receive, send)
                return

        received_bytes = 0
        response_started = False

        async def limited_receive() -> Message:
            nonlocal received_bytes

            message = await receive()

            if message["type"] == "http.request":
                received_bytes += len(message.get("body", b""))

                if received_bytes > self.max_bytes:
                    raise _RequestBodyTooLarge(413, f"Request body exceeds the {self.max_bytes} byte limit.")

            return message

        async def tracked_send(message: Message) -> None:
            nonlocal response_started

            if message["type"] == "http.response.start":
                response_started = True

            await send(message)

        try:
            await self.app(scope, limited_receive, tracked_send)
        except _RequestBodyTooLarge:
            if response_started:
                raise

            await JSONResponse(
                status_code=413,
                content={
                    "detail": (
                        f"Request body exceeds the "
                        f"{self.max_bytes} byte limit."
                    )
                },
            )(scope, receive, send)
