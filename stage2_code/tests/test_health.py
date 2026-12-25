"""Smoke tests for FastAPI health endpoint, Trace ID propagation, and 2D RBAC."""

import httpx

from solar_cz_ai.core.security import ClearanceLevel, RoleCode, UserContext, WorkshopId
from solar_cz_ai.main import create_app


async def test_healthz_generates_and_propagates_trace_id() -> None:
    app = create_app()
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp_auto = await client.get("/healthz")
        assert resp_auto.status_code == 200
        body_auto = resp_auto.json()
        assert body_auto["status"] == "ok"
        assert body_auto["service"] == "solar-cz-ai-hub"
        assert body_auto["trace_id"]
        assert resp_auto.headers["X-Trace-ID"] == body_auto["trace_id"]

        resp_custom = await client.get("/healthz", headers={"X-Trace-ID": "trace-custom-001"})
        assert resp_custom.status_code == 200
        assert resp_custom.headers["X-Trace-ID"] == "trace-custom-001"
        assert resp_custom.json()["trace_id"] == "trace-custom-001"


def test_user_context_2d_rbac_isolation() -> None:
    operator_ws1 = UserContext(
        user_id="u_op_01",
        username="zhangsan",
        role=RoleCode.OPERATOR,
        max_clearance=ClearanceLevel.L1_PUBLIC,
        allowed_workshops=[WorkshopId.WS_01],
    )
    assert operator_ws1.can_access_workshop(WorkshopId.WS_01) is True
    assert operator_ws1.can_access_workshop("WS-02") is False
    assert operator_ws1.can_access_clearance(ClearanceLevel.L1_PUBLIC) is True
    assert operator_ws1.can_access_clearance(ClearanceLevel.L3_PROCESS_SECRET) is False

    prod_mgr_ws1 = UserContext(
        user_id="u_mgr_01",
        username="wangmgr",
        role=RoleCode.PROD_MGR,
        max_clearance=ClearanceLevel.L4_COST_FINANCE,
        allowed_workshops=[WorkshopId.WS_01],
        can_approve_types=["LOCK", "REPAIR", "HOTZONE_REPLACE"],
    )
    assert prod_mgr_ws1.can_access_workshop(WorkshopId.WS_01) is True
    assert prod_mgr_ws1.can_access_workshop(WorkshopId.WS_02) is False
    assert prod_mgr_ws1.can_access_clearance(ClearanceLevel.L4_COST_FINANCE) is True

    director = UserContext(
        user_id="u_dir_01",
        username="liudirector",
        role=RoleCode.PLANT_DIRECTOR,
        max_clearance=ClearanceLevel.L4_COST_FINANCE,
        allowed_workshops=[WorkshopId.WS_01, WorkshopId.WS_02],
        can_approve_types=["LOCK", "DOWNGRADE", "REPAIR", "HOTZONE_REPLACE", "RECIPE_TUNE"],
    )
    assert director.can_access_workshop(WorkshopId.WS_01) is True
    assert director.can_access_workshop(WorkshopId.WS_02) is True
    assert director.can_access_clearance(ClearanceLevel.L4_COST_FINANCE) is True
