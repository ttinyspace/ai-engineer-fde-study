from pydantic import BaseModel, Field


class BlockRequest(BaseModel):
    delay_sec: float = Field(..., description="Delay between blocks in seconds.")
    simulate_error: bool = Field(default=False, description="Simulate error.")