"""Emit request telemetry without recording request data or raw URLs."""

import json
import logging
from time import perf_counter
from uuid import uuid4


logger = logging.getLogger(__name__)


class RequestLoggingMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        started = perf_counter()
        status_code = None
        outcome = "incomplete"

        async def send_with_request_id(message):
            nonlocal status_code, outcome
            if message["type"] == "http.response.start":
                status_code = message["status"]
                message = {
                    **message,
                    "headers": [*message.get("headers", []), (b"x-request-id", request_id.encode("ascii"))],
                }
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                outcome = "complete"

        try:
            await self.app(scope, receive, send_with_request_id)
        except Exception:
            outcome = "error"
            raise
        finally:
            route = getattr(scope.get("route"), "path", "unmatched")
            logger.info(json.dumps({
                "event": "http_request",
                "request_id": request_id,
                "method": scope["method"],
                "route": route,
                "status_code": status_code,
                "outcome": outcome,
                "duration_ms": round((perf_counter() - started) * 1000, 2),
            }))
