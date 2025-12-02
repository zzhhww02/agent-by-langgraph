"""搜索节点模块"""
from typing import Dict, Any
from loguru import logger
from state.state import AgentState
from tools.search_tools import tavily_search


class FirstSearchNode:
    def __init__(self, llm):
        self.llm = llm

    def run(self, state: AgentState) -> Dict[str, Any]:
        current_para_idx = state.current_paragraph_index
        paragraphs = state.paragraphs

        if current_para_idx >= len(paragraphs):
            logger.error(f"无效段落索引: {current_para_idx}")
            return {"search_query": "无效段落索引"}

        current_para = paragraphs[current_para_idx]
        logger.info(f"生成首次搜索查询，段落: {current_para.title}")

        # 简化搜索查询生成
        search_query = f"{current_para.title} {state.query}"
        logger.info(f"生成的搜索查询: {search_query}")

        # 直接调用搜索工具
        search_results = tavily_search.invoke({"query": search_query, "max_results": 3})

        return {
            "search_query": search_query,
            "search_results": search_results
        }


class ReflectionNode:
    def __init__(self, llm):
        self.llm = llm

    def run(self, state: AgentState) -> Dict[str, Any]:
        current_para_idx = state.current_paragraph_index
        paragraphs = state.paragraphs

        if current_para_idx >= len(paragraphs):
            logger.error(f"无效段落索引: {current_para_idx}")
            return {"search_query": "无效段落索引"}

        current_para = paragraphs[current_para_idx]
        latest_summary = current_para.research.latest_summary
        # 从state中获取当前反思次数
        reflection_count = state.current_reflection_count

        logger.info(f"生成反思查询，段落: {current_para.title}，反思次数: {reflection_count + 1}")

        # 生成反思查询，更具体地基于当前总结的不足
        prompt = f"""
        基于当前总结，生成一个能补充信息的搜索查询：

        段落标题: {current_para.title}
        当前总结: {latest_summary}

        请生成一个搜索查询，用于获取当前总结中可能缺失的关键信息或更深入的细节。
        直接返回搜索查询，不需要其他内容。
        """

        response = self.llm.invoke("你是一个专业的搜索查询生成助手。", prompt)
        search_query = response.content.strip()

        # 如果生成的查询太宽泛，使用默认查询
        if not search_query or len(search_query) < 5:
            search_query = f"补充信息 {current_para.title} {state.query}"

        logger.info(f"生成的反思查询: {search_query}")

        # 直接调用搜索工具
        search_results = tavily_search.invoke({"query": search_query, "max_results": 3})

        return {
            "search_query": search_query,
            "search_results": search_results
        }