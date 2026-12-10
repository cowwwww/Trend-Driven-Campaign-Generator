"""Strict generated-output contract shared by API schema and local validation."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

class Contract(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)

class Script(Contract):
    hook: str = Field(min_length=1)
    body: str = Field(min_length=1)
    cta: str = Field(min_length=1)

class Video(Contract):
    title: str
    type: Literal['Trend Hook','Challenge Video','Comparison Video','Story Video','Results Video']
    format: str
    algorithm_analysis: str
    fine_tuning: str
    best_post_time: str
    content_strategy: str
    music_and_sound: str
    visual_style: str
    thumbnail_direction: str
    product_execution_example: str
    schedule_day: int = Field(ge=1,le=30)
    goal: str
    icon: str
    trend: str
    script: Script
    estimated_length: str

class Milestone(Contract):
    week: int
    target: str
    kpi: str

class Campaign(Contract):
    product: str
    audience: str
    goal: str
    campaign_creative_summary: str
    videos: list[Video] = Field(min_length=5,max_length=5)
    milestones: list[Milestone]
