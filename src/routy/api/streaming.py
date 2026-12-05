"""StreamingResponse that always closes its body iterator.

Starlette cancels the streaming task when the client disconnects; closing the generator here
guarantees its ``finally`` runs promptly, which closes the upstream provider connection and
records telemetry with status ``client_disconnected``.
"""

from __future__ import annotations

import anyio
from starlette.responses import StreamingResponse


class ClosingStreamingResponse(StreamingResponse):
    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            aclose = getattr(self.body_iterator, "aclose", None)
            if aclose is not None:
                with anyio.CancelScope(shield=True):
                    await aclose()
