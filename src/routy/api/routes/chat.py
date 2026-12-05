"""POST /v1/chat/completions and POST /v1/completions (OpenAI-compatible)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from ...core.request_context import RequestContext
from ...core.request_validator import ChatCompletionRequest, CompletionRequest
from ..deps import get_gateway, require_inference_key, require_route_key
from ..streaming import ClosingStreamingResponse

router = APIRouter(prefix="/v1", tags=["inference"])

_SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"}


async def _respond(request: Request, body, ctx: RequestContext):
    gw = get_gateway(request)
    result = await gw.infer(body, ctx)
    headers = {**result.headers, "x-routy-request-id": ctx.request_id}
    if result.stream is not None:
        return ClosingStreamingResponse(result.stream, media_type="text/event-stream",
                                        headers={**_SSE_HEADERS, **headers})
    return JSONResponse(result.body, headers=headers)


@router.post("/chat/completions")
async def chat_completions(body: ChatCompletionRequest, request: Request,
                           ctx: RequestContext = Depends(require_inference_key)):
    return await _respond(request, body, ctx)


@router.post("/completions")
async def completions(body: CompletionRequest, request: Request,
                      ctx: RequestContext = Depends(require_inference_key)):
    return await _respond(request, body, ctx)


@router.post("/route")
async def route(body: ChatCompletionRequest, request: Request, ctx: RequestContext = Depends(require_route_key)):
    """Which model Routy would use for this request, with predictions; nothing is executed or billed."""
    return JSONResponse(await get_gateway(request).route(body, ctx), headers={"x-routy-request-id": ctx.request_id})
