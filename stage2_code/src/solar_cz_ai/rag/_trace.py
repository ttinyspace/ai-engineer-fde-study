"""RAG 流水线日志预览辅助模块（零第三方依赖）。

抽离为独立小模块的理由：
- 同时被 `mineru_loader.py`（Phase 1 解析）和 `chunker.py`（Phase 2 切分）复用，避免重复代码；
- 仅用于 `DEBUG` 追踪日志格式化，正常业务关闭 DEBUG 时不会被调用，零额外性能开销。
"""

from __future__ import annotations

# 全局预览截断上限（字符数）：默认 120 字防止单条超长表格刷屏；设为 0 表示完整输出不截断
_preview_limit: int = 120


def set_preview_limit(limit: int) -> None:
    """设置日志文本预览最大字符数（0 表示不截断，完整打印）。"""
    global _preview_limit
    # 兜底防止传入负数，保证语义清晰（0=不截断，>0=最大显示字符数）
    _preview_limit = max(0, int(limit))


def get_preview_limit() -> int:
    """读取当前日志文本预览最大字符数（供追踪脚本在 finally 中还原现场）。"""
    return _preview_limit


def preview(text: str, limit: int | None = None) -> str:
    """将文本压缩为单行便于日志阅读，必要时附加原文字数提示。"""
    if not text:
        return ""
    # 允许单次调用临时覆盖全局上限（例如标题只看 40 字，正文看全局 120 字）
    eff_limit = _preview_limit if limit is None else max(0, int(limit))
    # 将 Windows/Unix/旧 Mac 三种换行统一替换为可视符号 ↵，确保一条日志占一行、方便搜索定位
    normalized = text.replace("\r\n", "↵").replace("\n", "↵").replace("\r", "↵")
    if eff_limit > 0 and len(normalized) > eff_limit:
        return f"{normalized[:eff_limit]}...(共{len(text)}字)"
    return normalized


def short_bbox(bbox: list[float]) -> str:
    """将坐标框格式化为紧凑字符串（MinerU 输出 0~1 归一化坐标，保留 3 位小数足够定位）。"""
    if not bbox:
        return "[]"
    return "[" + ", ".join(f"{v:.3f}" for v in bbox) + "]"
