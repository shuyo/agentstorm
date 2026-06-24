"""Persona data model per brainstorm_system_design.md section 2-2.

Each persona carries four attribute groups:
- basic: 基本属性 (age/gender/location/occupation/family/info sources)
- judgment: 価値観・判断軸 (priorities/risk stance/attitude to change)
- presence: 存在感属性 (flavor details that ground a persona's voice;
  surfaced sparingly -- 1-2 per turn -- not recited every time)
- speech: 発言スタイル・くせ (tone, biases, things this persona would never say)
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

IncomeFeel = Literal["余裕あり", "普通", "ギリギリ"]
TalkStyle = Literal["結論から話す", "状況説明から話す"]


class BasicAttributes(BaseModel):
    age: str = Field(min_length=1)
    gender: str = Field(min_length=1)
    location: str = Field(min_length=1)
    occupation: str = Field(min_length=1)
    family: str = Field(min_length=1)
    info_sources: str = Field(min_length=1)


class ValueJudgment(BaseModel):
    priority: str = Field(min_length=1, description="何を最優先に物事を判断するか")
    risk_stance: str = Field(min_length=1, description="リスクへの姿勢")
    change_attitude: str = Field(min_length=1, description="変化・イノベーションへの態度")


class PresenceAttributes(BaseModel):
    hobby: str = Field(min_length=1, description="意外性のある趣味")
    hometown_trace: str = Field(min_length=1, description="出身地と、そこから来る価値観の痕跡")
    motto: str = Field(min_length=1, description="座右の銘")
    biggest_failure: str = Field(min_length=1, description="人生で一番失敗した経験")
    influence: str = Field(min_length=1, description="影響を受けた本・映画・人物")
    contrasting_person: str = Field(min_length=1, description="自分と全然違うタイプの身近な人物")
    analogy_genre: str = Field(min_length=1, description="よく使うたとえ話のジャンル")
    weak_point_word: str = Field(min_length=1, description="これを言われると黙る弱点ワード")
    income_feel: IncomeFeel
    talk_style: TalkStyle


class SpeechStyle(BaseModel):
    tone: str = Field(min_length=1, description="話し方の特徴（語調・口癖）")
    biases: str = Field(min_length=1, description="陥りがちな思考バイアス")
    never_says: str = Field(min_length=1, description="絶対に言わないこと／言いそうにないこと")


class PersonaDefinition(BaseModel):
    id: str = Field(pattern=r"^P-(?:[0-9]{2}|dynamic-[0-9]{2})$")
    name: str = Field(min_length=1)
    summary: str = Field(min_length=1, description="属性サマリー")
    value_tags: list[str] = Field(min_length=1, description="主な価値観タグ")
    basic: BasicAttributes
    judgment: ValueJudgment
    presence: PresenceAttributes
    speech: SpeechStyle
    # F14: True のペルソナは常に disagree/question で bid し、
    #      審査員として発言する専用プロンプトが使われる
    critic_mode: bool = False
