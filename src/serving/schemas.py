from pydantic import BaseModel, Field


class RecommendRequest(BaseModel):
    user_id: str
    session_item_ids: list[str] = []  # most recent items in this session, chronological
    n: int = Field(default=30, ge=1, le=100)


class RankedItem(BaseModel):
    video_id: str
    score: float


class RecommendResponse(BaseModel):
    user_id: str
    items: list[RankedItem]
    latency_ms: float
