"""报告格式化节点模块"""
from typing import Dict, Any
from datetime import datetime
from loguru import logger
from state.state import AgentState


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