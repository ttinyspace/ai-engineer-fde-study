from pydantic import BaseModel, Field, field_validator

ALLOWED_MODELS = {
    "deepseek-v4.1-flash-1017",
    "deepseek-v4-pro",
    "gemini-4-neon",
    "gemini-4-argon",
    "gemini-3.1-pro-preview",
    "gemini-3.8-flash",
    "gpt-6.2-astra",
    "gpt-5.4",
}

class ChatRequest(BaseModel):
    prompt: str =Field(...,min_length=1,max_length=500)
    model: str = Field(default="deepseek-v4.1-flash-1017")

    @field_validator("prompt")
    @classmethod
    def strip_and_check_prompt(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("prompt 不能为空白字符")
        return cleaned

    @field_validator("model")
    @classmethod
    def check_model_whitelist(cls, v: str) -> str:
        if v not in ALLOWED_MODELS:
            raise ValueError(f"不支持的模型: {v}")
        return v