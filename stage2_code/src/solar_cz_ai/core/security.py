"""2D RBAC security domain models (Function Clearance x Workshop Scope)."""

from enum import IntEnum, StrEnum

from pydantic import BaseModel, Field


class RoleCode(StrEnum):
    """Six core roles in the Solar-CZ crystal pulling plant."""

    OPERATOR = "operator"
    MAINTENANCE = "maintenance"
    QA = "qa"
    PROCESS_ENG = "process_eng"
    PROD_MGR = "prod_mgr"
    PLANT_DIRECTOR = "plant_director"


class ClearanceLevel(IntEnum):
    """Four-tier document and data sensitivity levels."""

    L1_PUBLIC = 1
    L2_QUALITY_EQUIP = 2
    L3_PROCESS_SECRET = 3
    L4_COST_FINANCE = 4


class WorkshopId(StrEnum):
    """Physical crystal pulling workshops (approx. 700 furnaces each)."""

    WS_01 = "WS-01"
    WS_02 = "WS-02"


class UserContext(BaseModel):
    """Verified user RBAC context propagated from Java Auth Gateway."""

    user_id: str = Field(..., min_length=1)
    username: str = Field(..., min_length=1)
    role: RoleCode
    max_clearance: ClearanceLevel
    allowed_workshops: list[WorkshopId] = Field(default_factory=list)
    can_approve_types: list[str] = Field(default_factory=list)

    def can_access_workshop(self, workshop_id: WorkshopId | str) -> bool:
        """Check whether the user is authorized for the given workshop."""
        target = workshop_id.value if isinstance(workshop_id, WorkshopId) else workshop_id
        return any(ws.value == target for ws in self.allowed_workshops)

    def can_access_clearance(self, level: ClearanceLevel | int) -> bool:
        """Check whether the user meets the required security clearance level."""
        return int(self.max_clearance) >= int(level)
