"""CLI entry for paper RAG agent."""

from __future__ import annotations

import argparse
from pathlib import Path

from langchain_core.documents import Document

from paper_rag_agent.container import AppContainer


def _parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="Paper analysis RAG CLI")
    parser.add_argument("--pdf", type=str, default=None, help="PDF file path")
    return parser.parse_args()


def _format_sources(contexts: list[Document]) -> str:
    """提取并格式化来源页码，便于答案溯源。"""
    page_numbers = sorted(
        {
            int(doc.metadata["page"])
            for doc in contexts
            if isinstance(doc.metadata.get("page"), int)
        }
    )
    if not page_numbers:
        return "未找到来源页码"
    return "、".join(str(page) for page in page_numbers)


def _resolve_pdf_path(raw_path: str | None) -> Path:
    """解析 PDF 路径：优先命令行参数，否则进入交互输入。"""
    if raw_path:
        candidate = raw_path
    else:
        candidate = input("PDF path> ").strip()
    if not candidate:
        raise ValueError("未提供 PDF 路径。")
    pdf_path = Path(candidate).expanduser().resolve()
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF 不存在: {pdf_path}")
    return pdf_path


def main() -> None:
    """CLI 主循环：加载论文后持续问答。"""
    args = _parse_args()
    pdf_path = _resolve_pdf_path(args.pdf)

    container = AppContainer.build()
    container.rag_service.index_pdf(pdf_path)

    print(f"已加载论文: {pdf_path}")
    print("输入问题开始检索问答，输入 exit/quit 结束。")

    while True:
        question = input("Question> ").strip()
        if question.lower() in {"exit", "quit"}:
            print("Bye.")
            break
        if not question:
            continue

        # LangGraph 负责“先检索后回答”的固定执行顺序。
        state = container.rag_graph.invoke({"question": question})
        answer = str(state.get("answer", "")).strip()
        contexts = state.get("contexts", [])

        print("\nAnswer:")
        print(answer or "未生成答案。")
        print(f"\nSources(页码): {_format_sources(contexts)}\n")
