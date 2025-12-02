"""报告结构节点模块"""
import json
from typing import Dict, Any
from loguru import logger
from prompts.prompts import SYSTEM_PROMPT_REPORT_STRUCTURE
from state.state import AgentState, Paragraph, Research


class ReportStructureNode:
    def __init__(self, llm):
        self.llm = llm

    def run(self, state: AgentState) -> Dict[str, Any]:
        query = state.query
        logger.info(f"生成报告结构，查询: {query}")

        # 使用prompt生成报告结构
        prompt = f"""
        请为查询"{query}"生成一个报告结构，包含2个段落：
        1. 研究概述 - 关于{query}的总体概述和分析
        2. 深度分析 - {query}的详细分析和应用
        """

        # 调用LLM生成报告结构（使用prompt）
        response = self.llm.invoke(SYSTEM_PROMPT_REPORT_STRUCTURE, query)

        # 解析LLM响应中的JSON
        try:
            # 假设LLM返回的是JSON格式
            paragraphs_data = json.loads(response.content)
        except:
            # 如果解析失败，使用默认结构
            paragraphs_data = [
                {
                    "title": "研究概述",
                    "content": f"关于{query}的总体概述和分析"
                },
                {
                    "title": "深度分析",
                    "content": f"{query}的详细分析和应用"
                }
            ]

        # 构建段落列表
        new_paragraphs = []
        for i, para_data in enumerate(paragraphs_data):
            new_paragraphs.append(Paragraph(
                title=para_data.get("title", f"段落 {i + 1}"),
                content=para_data.get("content", ""),
                research=Research(
                    search_history=[],
                    latest_summary="",
                    reflection_iteration=0,
                    is_completed=False
                ),
                order=i
            ))

        # 保留原始状态的其他字段
        return {
            "report_title": f"关于'{query}'的深度研究报告",
            "paragraphs": new_paragraphs,
            "current_paragraph_index": 0,
            "reflection_step": "first_search",
            "current_reflection_count": 0
        }