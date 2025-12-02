"""搜索工具模块"""
import os
from typing import List, Dict, Any
from tavily import TavilyClient
from langchain.tools import tool
from loguru import logger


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