"""条件判断函数模块"""
from typing import Dict, Any
from loguru import logger
from state.state import AgentState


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