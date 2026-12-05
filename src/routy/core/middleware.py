"""Pure ASGI middleware (no BaseHTTPMiddleware, so streaming responses are never buffered)."""

from __future__ import annotations

import json
import logging
import time

from .request_context import new_request_id, request_id_var

log = logging.getLogger("routy.access")


class RequestIdMiddleware:
    """Assigns a request id, exposes it as ``x-request-id`` and logs the request lifecycle."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        rid = new_request_id()
        scope.setdefault("state", {})["request_id"] = rid
        token = request_id_var.set(rid)
        t0 = time.perf_counter()
        status = {"code": 500}

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
                headers = list(message.get("headers", []))
                headers.append((b"x-request-id", rid.encode()))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            log.info("request completed", extra={"method": scope.get("method"), "path": scope.get("path"),
                                                 "status": status["code"],
                                                 "duration_ms": round((time.perf_counter() - t0) * 1000, 1)})
            request_id_var.reset(token)


class BodySizeLimitMiddleware:
    """Rejects bodies larger than ``max_bytes`` with 413, counting actual bytes received
    (Content-Length alone can be absent or wrong)."""

    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") in ("GET", "HEAD", "OPTIONS"):
            return await self.app(scope, receive, send)
        for k, v in scope.get("headers", []):
            if k == b"content-length":
                try:
                    if int(v) > self.max_bytes:
                        return await self._reject(send)
                except ValueError:
                    return await self._reject(send, 400, "Invalid Content-Length header.")
        chunks: list[bytes] = []
        size = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body = message.get("body", b"")
            size += len(body)
            if size > self.max_bytes:
                return await self._reject(send)
            chunks.append(body)
            if not message.get("more_body", False):
                break
        full = b"".join(chunks)
        replayed = False

        async def replay():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": full, "more_body": False}
            return await receive()  # subsequent calls: disconnect notifications

        await self.app(scope, replay, send)

    async def _reject(self, send, status: int = 413, message: str | None = None):
        body = json.dumps({"error": {"message": message or f"Request body exceeds {self.max_bytes} bytes.",
                                     "type": "invalid_request_error", "param": None,
                                     "code": "request_too_large" if status == 413 else "invalid_request"}}).encode()
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})
