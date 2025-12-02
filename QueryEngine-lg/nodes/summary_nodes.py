"""总结节点模块"""
from typing import Dict, Any
from datetime import datetime
from loguru import logger
from state.state import AgentState, Search


class FirstSummaryNode:
    def __init__(self, llm):
        self.llm = llm

    def run(self, state: AgentState) -> Dict[str, Any]:
        current_para_idx = state.current_paragraph_index
        paragraphs = state.paragraphs

        if current_para_idx >= len(paragraphs):
            logger.error(f"无效段落索引: {current_para_idx}")
            return {}

        current_para = paragraphs[current_para_idx]
        search_results = state.search_results
        logger.info(f"生成首次总结，段落: {current_para.title}，搜索结果数: {len(search_results)}")

        # 格式化搜索结果
        formatted_content = ""
        for i, result in enumerate(search_results):
            formatted_content += f"{i + 1}. {result['title']}\n{result['content'][:100]}...\n\n"

        prompt = f"""
        基于以下搜索结果为段落 "{current_para.title}" 生成总结:

        搜索查询: {state.search_query}
        搜索结果:
        {formatted_content}

        请生成一段详细的总结，整合所有相关信息。
        直接返回总结内容，不需要JSON格式。
        """

        response = self.llm.invoke("你是一个专业的文本总结助手。", prompt)
        summary = response.content
        logger.info("成功生成首次总结")

        # 更新当前段落的研究信息
        updated_paragraphs = []
        for i, para in enumerate(paragraphs):
            if i == current_para_idx:
                # 更新段落的研究信息 - 使用model_copy()替代copy()
                updated_para = para.model_copy()
                updated_para.research = updated_para.research.model_copy()
                updated_para.research.latest_summary = summary

                # 添加搜索历史
                updated_search_history = updated_para.research.search_history.copy()
                for result in search_results:
                    updated_search_history.append(Search(
                        query=state.search_query,
                        url=result.get('url', ''),
                        title=result.get('title', ''),
                        content=result.get('content', ''),
                        score=result.get('score'),
                        timestamp=datetime.now().isoformat()
                    ))
                updated_para.research.search_history = updated_search_history
                updated_paragraphs.append(updated_para)
            else:
                updated_paragraphs.append(para)

        return {
            "paragraphs": updated_paragraphs,
            "reflection_step": "after_first_summary"
        }


class ReflectionSummaryNode:
    def __init__(self, llm):
        self.llm = llm

    def run(self, state: AgentState) -> Dict[str, Any]:
        current_para_idx = state.current_paragraph_index
        paragraphs = state.paragraphs

        if current_para_idx >= len(paragraphs):
            logger.error(f"无效段落索引: {current_para_idx}")
            return {}

        current_para = paragraphs[current_para_idx]
        latest_summary = current_para.research.latest_summary
        search_results = state.search_results
        # 从state中获取当前反思次数
        reflection_count = state.current_reflection_count

        logger.info(f"生成反思总结，段落: {current_para.title}，反思次数: {reflection_count + 1}")

        # 格式化新搜索结果
        formatted_content = ""
        for i, result in enumerate(search_results):
            formatted_content += f"{i + 1}. {result['title']}\n{result['content'][:100]}...\n\n"

        prompt = f"""
        基于新的搜索结果更新段落 "{current_para.title}" 的总结:

        当前总结: {latest_summary}
        新搜索结果:
        {formatted_content}

        请整合新信息到现有总结中，生成更新后的总结。
        注意保持总结的连贯性和完整性。
        直接返回更新后的总结内容，不需要JSON格式。
        """

        response = self.llm.invoke("你是一个专业的文本更新和整合助手。", prompt)
        updated_summary = response.content
        logger.info("成功生成反思总结")

        # 更新当前段落的研究信息
        updated_paragraphs = []
        for i, para in enumerate(paragraphs):
            if i == current_para_idx:
                updated_para = para.model_copy()
                updated_para.research = updated_para.research.model_copy()
                updated_para.research.latest_summary = updated_summary
                # 添加搜索历史
                updated_search_history = updated_para.research.search_history.copy()
                for result in search_results:
                    updated_search_history.append(Search(
                        query=state.search_query,
                        url=result.get('url', ''),
                        title=result.get('title', ''),
                        content=result.get('content', ''),
                        score=result.get('score'),
                        timestamp=datetime.now().isoformat()
                    ))
                updated_para.research.search_history = updated_search_history
                # 增加反思次数
                updated_para.research.reflection_iteration = reflection_count + 1
                updated_paragraphs.append(updated_para)
            else:
                updated_paragraphs.append(para)

        # 同时更新current_reflection_count
        return {
            "paragraphs": updated_paragraphs,
            "current_reflection_count": reflection_count + 1,
            "reflection_step": f"after_reflection_{reflection_count + 1}"
        }