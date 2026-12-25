"""FastAPI application factory with Trace ID propagation middleware."""

from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar
from pathlib import Path
from uuid import uuid4

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from openai import AsyncOpenAI

from solar_cz_ai.api.async_lab import router as async_router
from solar_cz_ai.api.diagnosis import router as diagnosis_router
from solar_cz_ai.api.fc import router as fc_router
from solar_cz_ai.api.FluxDemo import router as flux_router
from solar_cz_ai.api.health import router as health_router
from solar_cz_ai.core.config import get_settings
from solar_cz_ai.gateway.tools import router as tc_router

CHAT_HTML_PATH = Path(__file__).resolve().parent / "static" / "chat.html"



trace_id_ctx: ContextVar[str] = ContextVar("trace_id", default="")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()

    app.state.async_client=httpx.AsyncClient(
        timeout=httpx.Timeout(read=30,write=5,connect=5,pool=5),
        limits=httpx.Limits(max_connections=100,max_keepalive_connections=20)
    )

    app.state.openAI_client=AsyncOpenAI(
        api_key=settings.llm_primary_api_key.get_secret_value(),
        base_url=settings.llm_primary_base_url,
        max_retries=0,
        http_client=httpx.AsyncClient(
            timeout=httpx.Timeout(read=90,write=5,connect=5,pool=5),
            limits=httpx.Limits(max_connections=100,max_keepalive_connections=20)
        )

    )
    #备用模型
    app.state.openAI_fallback_client = AsyncOpenAI(
        api_key=settings.llm_fallback_api_key.get_secret_value(),
        base_url=settings.llm_fallback_base_url,
        max_retries=0,
        http_client=httpx.AsyncClient(
            timeout=httpx.Timeout(read=90, write=5, connect=5, pool=5),
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20)
        )

    )

    try:
        yield
    finally:
        await app.state.openAI_client.close()  # 会连带关闭上面注入的专用 http_client
        await app.state.openAI_fallback_client.close()
        await app.state.async_client.aclose()

def create_app() -> FastAPI:
    """Build and configure the Solar-CZ AI Hub FastAPI instance."""
    settings = get_settings()
    app = FastAPI(
        title="Solar-CZ AI Hub",
        version=settings.app_version,
        description="光伏拉晶制造 · 智能知识库与生产办理中枢",
        lifespan=lifespan
    )

    @app.middleware("http")
    async def inject_trace_id(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        incoming_trace_id = request.headers.get("X-Trace-ID")
        trace_id = incoming_trace_id.strip() if incoming_trace_id else str(uuid4())
        request.state.trace_id = trace_id
        token = trace_id_ctx.set(trace_id)
        try:
            response = await call_next(request)
        finally:
            trace_id_ctx.reset(token)
        response.headers["X-Trace-ID"] = trace_id
        return response

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Trace-ID"],
    )

    @app.get("/chat", include_in_schema=False)
    async def chat_page() -> FileResponse:
        """Serve the standalone SSE typewriter chat demo page."""
        return FileResponse(CHAT_HTML_PATH)

    app.include_router(health_router)
    app.include_router(async_router)
    app.include_router(flux_router)
    app.include_router(diagnosis_router)
    app.include_router(fc_router)
    app.include_router(tc_router)


    return app


app = create_app()



if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000,workers=1)