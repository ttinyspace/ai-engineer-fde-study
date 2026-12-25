"""Tool registry, Pydantic argument contracts, and Solar-CZ furnace query tools."""

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from openai.types.chat import ChatCompletionToolParam
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class GetFurnaceMetricsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workshop_id: Literal["W1", "W2"] = Field(
        description="车间编号：W1 代表一车间，W2 代表二车间"
    )
    furnace_code: str = Field(
        min_length=2,
        max_length=16,
        pattern=r"^[A-Z]\d{3}$",
        description="炉台编号，格式为 1 位大写字母加 3 位数字，例如 A018、B102",
    )


class ListRecentAlarmsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workshop_id: Literal["W1", "W2"] = Field(
        description="车间编号：W1 代表一车间，W2 代表二车间"
    )
    furnace_code: str = Field(
        pattern=r"^[A-Z]\d{3}$",
        description="炉台编号，格式例如 A018",
    )
    limit: int = Field(
        default=5,
        ge=1,
        le=20,
        description="返回最近报警条数，范围 1~20，默认 5",
    )


async def get_furnace_realtime_metrics(args: GetFurnaceMetricsArgs) -> dict[str, Any]:
    """根据校验通过的强类型 args 查询实时炉况指标。"""
    key = f"{args.workshop_id}:{args.furnace_code}"
    mock_db = {
        "W1:A018": {
            "workshop_id": "W1",
            "furnace_code": "A018",
            "phase": "等径生长",
            "crystal_length_mm": 620.5,
            "pull_speed_mm_min": 1.22,
            "heater_power_kw": 88.4,
            "melt_level_jitter_mm": 0.48,
            "status": "WARNING",
        },
        "W2:A018": {
            "workshop_id": "W2",
            "furnace_code": "A018",
            "phase": "等径生长",
            "crystal_length_mm": 410.0,
            "pull_speed_mm_min": 1.50,
            "heater_power_kw": 82.1,
            "melt_level_jitter_mm": 0.08,
            "status": "NORMAL",
        },
    }
    data = mock_db.get(key)
    if data is None:
        return {"found": False, "message": f"未找到 {key} 的实时采集数据"}
    return {"found": True, "metrics": data}


async def list_recent_alarms(args: ListRecentAlarmsArgs) -> dict[str, Any]:
    """查询指定炉台最近 N 条报警记录。"""
    key = f"{args.workshop_id}:{args.furnace_code}"
    if key == "W1:A018":
        alarms = [
            {
                "time": "2026-12-07 14:12:00",
                "code": "ALM_MELT_JITTER",
                "level": "HIGH",
                "detail": "等径阶段液面晃动幅度达到 0.48mm（阈值 0.15mm）",
            },
            {
                "time": "2026-12-07 13:40:00",
                "code": "ALM_HEATER_DRIFT",
                "level": "MEDIUM",
                "detail": "主加热器功率波动偏大",
            },
        ][: args.limit]
        return {"found": True, "alarms": alarms}
    return {"found": True, "alarms": []}


@dataclass(frozen=True)
class SingleTool:
    """单个已注册工具的完整元信息包。"""

    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[Any], Awaitable[dict[str, Any]]]

    def to_openai_tool(self) -> ChatCompletionToolParam:
        schema = self.args_model.model_json_schema()
        schema["additionalProperties"] = False
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "strict": True,
                "parameters": schema,
            },
        }


class ToolRegistry:
    """工具白名单注册中心：自动导出 Schema + 参数二次校验 + 统一执行。"""

    def __init__(self) -> None:
        self._tools: dict[str, SingleTool] = {}

    def register(self, tool: SingleTool) -> None:
        self._tools[tool.name] = tool

    def openai_tools(self) -> list[ChatCompletionToolParam]:
        return [t.to_openai_tool() for t in self._tools.values()]

    async def execute(self, name: str, raw_arguments: str) -> str:
        tool = self._tools.get(name)
        if tool is None:
            return json.dumps(
                {
                    "ok": False,
                    "error": f"未知工具 '{name}'。可选工具: {list(self._tools.keys())}",
                },
                ensure_ascii=False,
            )

        try:
            parsed_args = tool.args_model.model_validate_json(raw_arguments)
        except ValidationError as exc:
            return json.dumps(
                {"ok": False, "error": f"工具 '{name}' 参数校验失败，请修正后重试: {exc}"},
                ensure_ascii=False,
            )

        result = await tool.handler(parsed_args)
        return json.dumps({"ok": True, "data": result}, ensure_ascii=False)


def build_default_registry() -> ToolRegistry:
    """构建默认单晶炉业务只读工具集。"""
    registry = ToolRegistry()
    registry.register(
        SingleTool(
            name="get_furnace_realtime_metrics",
            description=(
                "查询指定车间和炉台的实时工艺运行指标"
                "（阶段、晶体长度、拉速、加热功率、液面晃动值、状态）。"
            ),
            args_model=GetFurnaceMetricsArgs,
            handler=get_furnace_realtime_metrics,
        )
    )
    registry.register(
        SingleTool(
            name="list_recent_alarms",
            description="查询指定车间和炉台最近发生的设备报警记录列表。",
            args_model=ListRecentAlarmsArgs,
            handler=list_recent_alarms,
        )
    )
    return registry
