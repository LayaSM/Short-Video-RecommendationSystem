from pydantic import BaseModel


class RecommendRequest(BaseModel):
    user_id: str
    session_item_ids: list[str] = []  # most recent items in this session, chronological
    n: int = 30


class RankedItem(BaseModel):
    video_id: str
    score: float


class RecommendResponse(BaseModel):
    user_id: str
    items: list[RankedItem]
    latency_ms: float
