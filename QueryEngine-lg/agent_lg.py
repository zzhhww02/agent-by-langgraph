"""深度搜索代理主模块"""
import os
from loguru import logger
from langgraph.graph import StateGraph, END

from state.state import AgentState
from nodes.llm_client import DeepSeekLLM
from nodes.structure_node import ReportStructureNode
from nodes.search_nodes import FirstSearchNode, ReflectionNode
from nodes.summary_nodes import FirstSummaryNode, ReflectionSummaryNode
from nodes.formatting_node import ReportFormattingNode
from nodes.conditional_functions import (
    should_continue_reflection,
    should_continue_paragraphs,
    increment_paragraph_index
)


def create_deep_search_agent_graph():
    """创建深度搜索代理图"""
    # 初始化DeepSeek LLM和搜索工具
    deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")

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
    os.environ["DEEPSEEK_API_KEY"] = ""
    os.environ["TAVILY_API_KEY"] = ""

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