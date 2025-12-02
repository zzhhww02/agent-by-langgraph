from typing import Dict, Any, List, Optional, Annotated
from pydantic import BaseModel, Field
from datetime import datetime

class Search(BaseModel):
    """单个搜索结果的状态"""
    query: str  # 搜索查询
    url: str  # 搜索结果的链接
    title: str  # 搜索结果标题
    content: str  # 搜索返回的内容
    score: Optional[float] = None  # 相关度评分
    timestamp: str  # 时间戳


class Research(BaseModel):
    """段落研究过程的状态"""
    search_history: List[Search] = Field(default_factory=list)  # 搜索记录列表
    latest_summary: str = ""  # 当前段落的最新总结
    reflection_iteration: int = 0  # 反思迭代次数
    is_completed: bool = False  # 是否完成研究


class Paragraph(BaseModel):
    """报告中单个段落的状态"""
    title: str  # 段落标题
    content: str  # 段落的预期内容（初始规划）
    research: Research = Field(default_factory=Research)  # 研究进度
    order: int  # 段落顺序


class AgentState(BaseModel):
    """LangGraph代理的状态"""
    query: str  # 原始查询
    report_title: str = ""  # 报告标题
    paragraphs: List[Paragraph] = Field(default_factory=list)  # 段落列表
    final_report: str = ""  # 最终报告内容
    is_completed: bool = False  # 是否完成
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    # LangGraph特定字段
    current_paragraph_index: int = 0  # 当前正在处理的段落索引
    max_reflections: int = 2  # 每个段落的最大反思次数
    search_query: str = ""  # 当前搜索查询
    search_results: List[Dict[str, Any]] = Field(default_factory=list)  # 最新搜索结果
    completed_paragraphs: int = 0  # 已完成的段落数量
    reflection_step: str = "start"  # 当前反思步骤（用于控制流程）
    # 用于跟踪当前段落的反思状态
    current_reflection_count: int = 0  # 当前段落的反思次数