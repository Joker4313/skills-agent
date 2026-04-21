"""Create model clients used by the RAG service."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_openai import ChatOpenAI, OpenAIEmbeddings


@dataclass(frozen=True)
class ClientConfig:
    """模型客户端运行时配置。"""

    api_key: str
    chat_model_name: str
    embedding_model_name: str
    api_base: str
    temperature: float


def build_chat_model(config: ClientConfig) -> ChatOpenAI:
    """构建对话模型（OpenAI 兼容协议，便于切换供应商）。"""
    return ChatOpenAI(
        api_key=config.api_key,
        model=config.chat_model_name,
        base_url=config.api_base,
        temperature=config.temperature,
    )


def build_embedding_model(config: ClientConfig) -> OpenAIEmbeddings:
    """构建向量嵌入模型（与对话模型复用同一网关配置）。"""
    return OpenAIEmbeddings(
        api_key=config.api_key,
        model=config.embedding_model_name,
        base_url=config.api_base,
    )
