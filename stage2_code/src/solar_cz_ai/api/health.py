"""Health check endpoint."""

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel

from solar_cz_ai.core.config import Settings, get_settings

router = APIRouter(tags=["system"])


class HealthResponse(BaseModel):
    """Structured health check payload."""

    status: str
    service: str
    version: str
    env: str
    trace_id: str


@router.get("/healthz", response_model=HealthResponse)
async def healthz(
    request: Request,
    settings: Settings = Depends(get_settings),  # noqa: B008
) -> HealthResponse:
    """Return service liveness metadata along with current trace_id."""
    trace_id = getattr(request.state, "trace_id", "")
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
        env=settings.app_env,
        trace_id=trace_id,
    )
