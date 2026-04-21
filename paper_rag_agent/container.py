"""Dependency container for the paper RAG app."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from paper_rag_agent.clients import ClientConfig, build_chat_model, build_embedding_model
from paper_rag_agent.graph import build_rag_graph
from paper_rag_agent.rag_service import PaperRAGService


class AppSettings(BaseSettings):
    """运行配置：优先读取环境变量，并支持 .env 本地覆盖。"""

    qwen_api_key: str = Field(alias="QWEN_API_KEY")
    qwen_model_name: str = Field(alias="QWEN_MODEL_NAME")
    qwen_api_base: str = Field(alias="QWEN_API_BASE")
    embedding_model_name: str = Field(alias="EMBEDDING_MODEL_NAME")

    llm_temperature: float = Field(default=0.2, alias="LLM_TEMPERATURE")
    short_text_threshold: int = Field(default=256, alias="RAG_SHORT_TEXT_THRESHOLD")
    group_size: int = Field(default=4, alias="RAG_GROUP_SIZE")
    min_chunk_size: int = Field(default=50, alias="RAG_MIN_CHUNK_SIZE")
    m3e_model_name: str = Field(default="moka-ai/m3e-base", alias="RAG_M3E_MODEL_NAME")
    retrieval_k: int = Field(default=4, alias="RAG_RETRIEVAL_K")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )


@dataclass
class AppContainer:
    """依赖容器：集中装配模型、RAG 服务与工作流。"""

    settings: AppSettings
    rag_service: PaperRAGService
    rag_graph: object

    @classmethod
    def build(cls) -> "AppContainer":
        # 统一在这里装配依赖，避免业务层散落初始化代码。
        settings = AppSettings()
        client_config = ClientConfig(
            api_key=settings.qwen_api_key,
            chat_model_name=settings.qwen_model_name,
            embedding_model_name=settings.embedding_model_name,
            api_base=settings.qwen_api_base,
            temperature=settings.llm_temperature,
        )
        rag_service = PaperRAGService(
            embeddings=build_embedding_model(client_config),
            chat_model=build_chat_model(client_config),
            short_text_threshold=settings.short_text_threshold,
            group_size=settings.group_size,
            min_chunk_size=settings.min_chunk_size,
            m3e_model_name=settings.m3e_model_name,
            retrieval_k=settings.retrieval_k,
        )
        rag_graph = build_rag_graph(rag_service)
        return cls(settings=settings, rag_service=rag_service, rag_graph=rag_graph)
