"""LangGraph workflow for paper RAG."""

from __future__ import annotations

from typing import TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from paper_rag_agent.rag_service import PaperRAGService


class RAGState(TypedDict, total=False):
    """图状态：输入问题，中间上下文，最终答案。"""

    question: str
    contexts: list[Document]
    answer: str


def build_rag_graph(service: PaperRAGService) -> CompiledStateGraph:
    """构建最小链路：先召回，再基于召回上下文回答。"""

    def retrieve_node(state: RAGState) -> RAGState:
        # 只做检索，不做回答，保持节点职责单一。
        contexts = service.retrieve(state["question"])
        return {"contexts": contexts}

    def answer_node(state: RAGState) -> RAGState:
        # 仅消费上一步上下文，生成最终答案。
        answer = service.answer_with_context(
            question=state["question"],
            contexts=state.get("contexts", []),
        )
        return {"answer": answer}

    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("answer", answer_node)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", END)
    return graph.compile()
