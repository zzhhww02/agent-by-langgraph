"""
Deep Search Agent with LangGraph - 使用Pydantic控制状态
修复流程图逻辑的完整实现 - 优化版本
"""
import json
from typing import Dict, Any, List, Optional, Annotated
from langgraph.graph import StateGraph, END
import operator
from datetime import datetime
import os
from loguru import logger
import requests
from tavily import TavilyClient
from langchain.tools import tool
from prompts.prompts import SYSTEM_PROMPT_REPORT_STRUCTURE

# 导入Pydantic
from pydantic import BaseModel, Field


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


class DeepSeekLLM:
    """自定义DeepSeek LLM客户端"""

    def __init__(self, api_key: str, base_url: str = "https://api.deepseek.com/v1"):
        self.api_key = api_key
        self.base_url = base_url

    def invoke(self, system_prompt: str, user_message: str):
        """调用DeepSeek API"""
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

        payload = {
            "model": "deepseek-chat",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            "temperature": 0.7,
            "max_tokens": 2000
        }

        try:
            response = requests.post(f"{self.base_url}/chat/completions",
                                     headers=headers, json=payload)
            response.raise_for_status()
            result = response.json()
            return type('Response', (), {'content': result['choices'][0]['message']['content']})()
        except Exception as e:
            logger.error(f"DeepSeek API调用失败: {e}")
            # 返回一个模拟响应
            return type('Response', (), {'content': f"API调用失败: {str(e)}"})()


@tool
def tavily_search(query: str, max_results: int = 3) -> List[Dict[str, Any]]:
    """
    Tavily搜索工具

    Args:
        query: 搜索查询
        max_results: 最大结果数量

    Returns:
        搜索结果列表
    """
    tavily_api_key = os.getenv("TAVILY_API_KEY")
    tavily = TavilyClient(api_key=tavily_api_key)

    try:
        results = tavily.search(query, search_depth="basic", max_results=max_results)
        formatted_results = []
        for result in results.get("results", []):
            formatted_results.append({
                'title': result.get('title', ''),
                'url': result.get('url', ''),
                'content': result.get('content', ''),
                'score': result.get('score', 0.0),
                'raw_content': result.get('raw_content', ''),
                'published_date': result.get('published_date', '')
            })
        logger.info(f"Tavily搜索完成，找到 {len(formatted_results)} 个结果")
        return formatted_results
    except Exception as e:
        logger.error(f"Tavily搜索失败: {e}")
        return []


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


class ReportFormattingNode:
    def __init__(self, llm):
        self.llm = llm

    def run(self, state: AgentState) -> Dict[str, Any]:
        paragraphs = state.paragraphs
        logger.info(f"格式化最终报告，共 {len(paragraphs)} 个段落")

        # 手动生成报告，避免API调用
        report_title = state.report_title or "深度研究报告"

        report_lines = [
            f"# {report_title}",
            "",
            f"*生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*",
            "",
            "---",
            ""
        ]

        for paragraph in paragraphs:
            if paragraph.research.latest_summary:
                report_lines.extend([
                    f"## {paragraph.title} [反思次数: {paragraph.research.reflection_iteration}]",
                    "",
                    paragraph.research.latest_summary,
                    "",
                    "---",
                    ""
                ])

        # 添加结论
        report_lines.extend([
            "## 结论",
            "",
            "本报告通过深度搜索和研究，对相关主题进行了全面分析。",
            "每个段落都经过了反思优化，以确保信息的准确性和完整性。",
            ""
        ])

        final_report = "\n".join(report_lines)
        logger.info("成功生成最终报告")

        return {
            "final_report": final_report,
            "is_completed": True
        }


def should_continue_reflection(state: AgentState) -> str:
    """判断是否继续反思"""
    current_para_idx = state.current_paragraph_index
    paragraphs = state.paragraphs

    if current_para_idx >= len(paragraphs):
        return "end_reflection"

    # 从state中获取当前反思次数
    reflection_count = state.current_reflection_count
    max_reflections = state.max_reflections  # 默认反思2次

    logger.info(f"反思判断: 当前次数={reflection_count}, 最大次数={max_reflections}")

    if reflection_count < max_reflections:
        logger.info(f"继续反思，当前次数: {reflection_count}，最大次数: {max_reflections}")
        return "continue_reflection"
    else:
        logger.info(f"达到最大反思次数: {reflection_count}，停止反思")
        return "end_reflection"


def should_continue_paragraphs(state: AgentState) -> str:
    """判断是否继续处理下一个段落"""
    current_idx = state.current_paragraph_index
    total_paragraphs = len(state.paragraphs)

    logger.info(f"段落判断: 当前索引={current_idx}, 总段落数={total_paragraphs}")

    if current_idx < total_paragraphs:
        logger.info(f"继续下一个段落，当前: {current_idx + 1}，总共: {total_paragraphs}")
        return "continue_to_next_paragraph"
    else:
        logger.info(f"所有段落处理完成")
        return "end_all_paragraphs"


def increment_paragraph_index(state: AgentState) -> Dict[str, Any]:
    """移动到下一个段落"""
    current_idx = state.current_paragraph_index
    new_idx = current_idx + 1

    logger.info(f"移动到下一个段落，从 {current_idx} 到 {new_idx}")

    return {
        "current_paragraph_index": new_idx,
        "completed_paragraphs": state.completed_paragraphs + 1,
        "current_reflection_count": 0,  # 重置反思计数
        "reflection_step": "first_search"  # 重置反思步骤
    }


def create_deep_search_agent_graph():
    """创建深度搜索代理图"""
    # 初始化DeepSeek LLM和搜索工具
    deepseek_api_key = os.getenv("DEEPSEEK_API_KEY", "sk-e5f733e280e0438d91442331be5621b7")

    logger.info("初始化深度搜索代理图")

    # 创建DeepSeek LLM客户端
    llm = DeepSeekLLM(api_key=deepseek_api_key)

    # 创建节点实例
    report_structure_node = ReportStructureNode(llm)
    first_search_node = FirstSearchNode(llm)
    first_summary_node = FirstSummaryNode(llm)
    reflection_node = ReflectionNode(llm)
    reflection_summary_node = ReflectionSummaryNode(llm)
    report_formatting_node = ReportFormattingNode(llm)

    # 构建图
    workflow = StateGraph(AgentState)

    # 添加所有节点
    workflow.add_node("generate_structure", lambda state: report_structure_node.run(state))
    workflow.add_node("first_search", lambda state: first_search_node.run(state))
    workflow.add_node("first_summary", lambda state: first_summary_node.run(state))
    workflow.add_node("reflection", lambda state: reflection_node.run(state))
    workflow.add_node("reflection_summary", lambda state: reflection_summary_node.run(state))
    workflow.add_node("next_paragraph", increment_paragraph_index)
    workflow.add_node("format_report", lambda state: report_formatting_node.run(state))

    # 设置入口点
    workflow.set_entry_point("generate_structure")

    # 主流程 - 简化版本
    workflow.add_edge("generate_structure", "first_search")
    workflow.add_edge("first_search", "first_summary")

    # 首次总结后判断是否需要反思
    workflow.add_conditional_edges(
        "first_summary",
        should_continue_reflection,
        {
            "continue_reflection": "reflection",
            "end_reflection": "next_paragraph"
        }
    )

    # 反思流程 - 搜索和总结都在reflection节点中完成
    workflow.add_edge("reflection", "reflection_summary")

    # 反思总结后回到判断
    workflow.add_conditional_edges(
        "reflection_summary",
        should_continue_reflection,
        {
            "continue_reflection": "reflection",
            "end_reflection": "next_paragraph"
        }
    )

    # 段落间决策
    workflow.add_conditional_edges(
        "next_paragraph",
        should_continue_paragraphs,
        {
            "continue_to_next_paragraph": "first_search",
            "end_all_paragraphs": "format_report"
        }
    )

    # 最终报告生成后结束
    workflow.add_edge("format_report", END)

    # 编译图
    graph = workflow.compile()
    logger.info("深度搜索代理图编译完成")
    return graph


# 使用示例
if __name__ == "__main__":
    # 设置日志
    logger.add("deep_search.log", rotation="10 MB", level="INFO")

    # 设置API密钥
    os.environ["DEEPSEEK_API_KEY"] = "sk-59cd26f1679b4535be45041855e0f1aa"
    os.environ["TAVILY_API_KEY"] = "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"

    graph = create_deep_search_agent_graph()

    # 示例输入 - 进一步简化
    initial_state = AgentState(
        query="人工智能在医疗诊断中的应用",
        max_reflections=1,  # 增加反思次数到2次
    ).model_dump()  # 使用model_dump()替代dict()

    # 执行图
    try:
        logger.info("开始执行深度搜索")
        result = graph.invoke(initial_state, {"recursion_limit": 100})  # 增加递归限制

        print("=" * 60)
        print("深度搜索完成!")
        print("=" * 60)
        print(f"处理了 {result.get('completed_paragraphs', 0)} 个段落")
        print(f"最终报告长度: {len(result.get('final_report', ''))} 字符")
        print("=" * 60)
        print("最终报告:")
        print("=" * 60)
        print(result["final_report"])

    except Exception as e:
        print(f"执行图时出错: {e}")
        import traceback

        traceback.print_exc()
        logger.error(f"执行错误: {e}")



