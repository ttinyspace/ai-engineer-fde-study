from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class FurnaceDiagnosisReport(BaseModel):
    # 必须禁止多余未知字段（对应 JSON Schema 的 additionalProperties: false，strict 模式强制要求）
    model_config = ConfigDict(extra="forbid")

    workshop_id: Literal["W1", "W2", "UNKNOWN"] = Field(
        description=(
            "所属车间编号：1车间填 W1，2车间填 W2；"
            "原文未提及或无法判断时必须填 UNKNOWN，严禁瞎猜"
        )
    )
    furnace_code: str = Field(
        description="炉台编号，例如 A018；原文未提及时填 UNKNOWN"
    )
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"] = Field(
        description="故障严重等级评估"
    )
    # 推理字段前置（外显工作记忆）：先写完分析原因，再决定下面的处置建议与是否需审批
    analysis_reasoning: str = Field(
        description="结合单晶硅拉晶工艺，分条推理产生该异常的可能物理与设备根因"
    )
    recommended_actions: list[str] = Field(
        description="按执行优先级排列的具体处置动作清单"
    )
    need_human_approval: bool = Field(
        description="若涉及停炉、大幅调整工艺参数等高危动作则为 true，常规巡检观察为 false"
    )


# 混合场景模板：前端既要展示“自然语言回复”，又要同时弹出“结构化工单卡片”
class ChatWithCardResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reply_markdown: str = Field(
        description="直接面向工艺员展示的友好自然语言回复（支持 Markdown 排版）"
    )
    diagnosis_card: FurnaceDiagnosisReport | None = Field(
        default=None,
        description="仅当用户描述了具体炉台异常需要建单时填写此对象；普通闲聊或工艺概念咨询填 null",
    )