"""Core RAG service for paper parsing, indexing and QA."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import fitz
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from openai import BadRequestError

from paper_rag_agent.semantic_chunker import SemanticChunker


def _is_model_access_denied_error(error: BadRequestError) -> bool:
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        payload = body.get("error", {})
        if isinstance(payload, dict):
            details = " ".join(
                [
                    str(payload.get("code", "")),
                    str(payload.get("type", "")),
                    str(payload.get("message", "")),
                ]
            )
            return "Model.AccessDenied" in details
    return "Model.AccessDenied" in str(error)


class PaperRAGService:
    """论文 RAG 核心服务：解析、分块、索引、召回、回答。"""

    def __init__(
        self,
        embeddings: Embeddings,
        chat_model: BaseChatModel,
        short_text_threshold: int = 256,
        group_size: int = 4,
        min_chunk_size: int = 50,
        m3e_model_name: str = "moka-ai/m3e-base",
        retrieval_k: int = 4,
    ) -> None:
        self._embeddings = embeddings
        self._chat_model = chat_model
        self._semantic_chunker = SemanticChunker(
            short_text_threshold=short_text_threshold,
            group_size=group_size,
            min_chunk_size=min_chunk_size,
            m3e_model_name=m3e_model_name,
        )
        self._retrieval_k = retrieval_k
        self._vector_store: FAISS | None = None
        self._pdf_path: Path | None = None

    def index_pdf(self, pdf_path: str | Path) -> None:
        """解析 PDF，并构建当前会话的 FAISS 向量索引。"""
        target = Path(pdf_path).expanduser().resolve()
        page_docs = self._parse_pdf(target)
        chunk_docs: list[Document] = []
        for page_doc in page_docs:
            chunks = self._semantic_chunker.split_text(page_doc.page_content)
            for chunk_index, chunk in enumerate(chunks, start=1):
                metadata = dict(page_doc.metadata)
                metadata["chunk_index"] = chunk_index
                chunk_docs.append(Document(page_content=chunk, metadata=metadata))
        if not chunk_docs:
            raise ValueError(f"PDF 切分后无可用文本内容: {target}")
        # 仅保留内存索引，满足当前需求的最小可用实现。
        try:
            self._vector_store = FAISS.from_documents(chunk_docs, self._embeddings)
        except BadRequestError as error:
            if _is_model_access_denied_error(error):
                raise RuntimeError(
                    "向量化模型访问被拒绝(Model.AccessDenied)。"
                    "请检查 API Key 权限、嵌入模型名称与服务商开通状态。"
                ) from error
            raise
        self._pdf_path = target

    def retrieve(self, question: str, top_k: int | None = None) -> list[Document]:
        """按问题检索最相关片段。"""
        if self._vector_store is None:
            raise RuntimeError("向量索引未构建，请先调用 index_pdf。")
        k = top_k if top_k is not None else self._retrieval_k
        return self._vector_store.similarity_search(question, k=k)

    def answer_with_context(self, question: str, contexts: Iterable[Document]) -> str:
        """基于召回片段生成答案。"""
        context_list = list(contexts)
        if not context_list:
            return "未检索到相关内容，无法基于论文上下文回答。"

        context_text = self._format_context(context_list)
        # 显式限制回答依据，降低脱离文档的幻觉风险。
        system_prompt = (
            "你是论文分析助手。只能依据给定的论文片段回答。"
            "若证据不足，请明确说“根据当前检索片段无法确定”。"
        )
        user_prompt = (
            f"问题：{question}\n\n"
            f"论文片段：\n{context_text}\n\n"
            "请输出简洁、结构化回答，并在要点后附上片段编号。"
        )
        try:
            response = self._chat_model.invoke(
                [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
            )
        except BadRequestError as error:
            if _is_model_access_denied_error(error):
                raise RuntimeError(
                    "对话模型访问被拒绝(Model.AccessDenied)。"
                    "请检查 API Key 权限、QWEN_MODEL_NAME 与服务商开通状态。"
                ) from error
            raise
        return str(response.content)

    def ask(self, question: str, top_k: int | None = None) -> dict[str, object]:
        """单次调用完成“检索 + 回答”。"""
        contexts = self.retrieve(question=question, top_k=top_k)
        answer = self.answer_with_context(question=question, contexts=contexts)
        return {"answer": answer, "contexts": contexts}

    def _parse_pdf(self, pdf_path: Path) -> list[Document]:
        """逐页提取文本，并附带来源元数据。"""
        docs: list[Document] = []
        with fitz.open(pdf_path) as pdf:
            for page_index, page in enumerate(pdf):
                text = page.get_text("text").strip()
                if not text:
                    continue
                docs.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": str(pdf_path),
                            "page": page_index + 1,
                        },
                    )
                )
        if not docs:
            raise ValueError(f"PDF 无可用文本内容: {pdf_path}")
        return docs

    @staticmethod
    def _format_context(contexts: list[Document]) -> str:
        """将召回片段格式化为可读上下文块。"""
        lines: list[str] = []
        for idx, doc in enumerate(contexts, start=1):
            page = doc.metadata.get("page", "?")
            lines.append(f"[片段{idx} | 第{page}页]\n{doc.page_content}")
        return "\n\n".join(lines)
