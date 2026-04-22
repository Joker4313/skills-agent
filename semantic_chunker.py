from __future__ import annotations

import math
import os
import re
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path

import fitz
import requests
import tiktoken
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from modelscope.hub.snapshot_download import snapshot_download
from pydantic import BaseModel, Field
from tqdm import tqdm
from sentence_transformers import SentenceTransformer


@dataclass(frozen=True, slots=True)
class ChunkerConfig:
    """语义切分服务的核心参数配置。"""

    chunk_size: int = 256
    chunk_overlap: int = 50
    first_content_page_index: int = 4
    last_content_page_index: int = 247
    semantic_chunk_group_size: int = 10
    max_parent_chunk_length: int = 512
    bottom_clip_height: int = 50
    min_chunk_length: int = 50
    min_text_length: int = 256
    request_timeout_seconds: float = 30.0


CONFIG = ChunkerConfig()
TOKEN_ENCODER = tiktoken.get_encoding("cl100k_base")
PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
SEMANTIC_CHUNKS_API_URL = os.getenv(
    "SEMANTIC_CHUNKER_API_URL",
    "http://127.0.0.1:6000/v1/semantic-chunks",
)
EMBEDDING_MODEL_ID = os.getenv(
    "SEMANTIC_CHUNKER_MODEL_ID",
    "AI-ModelScope/m3e-small",
)


def _build_text_splitter(config: ChunkerConfig) -> RecursiveCharacterTextSplitter:
    """基于 token 长度构建子块切分器，避免字符数与模型上下文不一致。"""
    return RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        separators=["\n\n", "\n"],
        length_function=lambda text: len(TOKEN_ENCODER.encode(text)),
    )


DEFAULT_TEXT_SPLITTER = _build_text_splitter(CONFIG)


def make_text_id(text: str) -> str:
    """为文本内容生成稳定 ID，便于去重和建立父子块关联。"""
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def split_sentences(text: str) -> list[str]:
    """按常见中英文标点切句。"""
    parts = re.split(r"(?<=[。！？!?；;])\s*", text.strip())
    return [part.strip() for part in parts if part.strip()]


def load_pdf_documents(
    file_path: str,
    config: ChunkerConfig = CONFIG,
) -> list[Document]:
    """从 PDF 中提取正文页，并为每页构造 LangChain Document。"""
    documents: list[Document] = []
    with fitz.open(file_path) as pdf:
        for page_index in tqdm(range(len(pdf))):
            if (
                page_index < config.first_content_page_index
                or page_index > config.last_content_page_index
            ):
                continue

            page = pdf.load_page(page_index)
            crop = fitz.Rect(
                0,
                0,
                page.rect.width,
                page.rect.height - config.bottom_clip_height,
            )
            # 页脚通常包含页码、版权或脚注，裁掉底部区域可以降低噪声。
            text = page.get_text(clip=crop).strip()
            if not text:
                continue

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "unique_id": make_text_id(text),
                        "source": file_path,
                        "page": page_index + 1,
                    },
                )
            )

    return documents


def chunk_documents(
    documents: list[Document],
    config: ChunkerConfig = CONFIG,
) -> list[Document]:
    """先生成语义父块，再生成带重叠的子块。"""
    chunked_documents: list[Document] = []

    for document in tqdm(documents):
        semantic_chunks = request_semantic_chunks(
            text=document.page_content,
            group_size=config.semantic_chunk_group_size,
            timeout=config.request_timeout_seconds,
        )

        parent_chunks: list[Document] = []
        for chunk_text in semantic_chunks:
            parent_metadata = deepcopy(document.metadata)
            parent_metadata["unique_id"] = make_text_id(chunk_text)
            parent_chunk = Document(page_content=chunk_text, metadata=parent_metadata)
            parent_chunks.append(parent_chunk)

            # 较短的父块可以直接参与召回，避免只保留细粒度子块导致语义丢失。
            if len(chunk_text) < config.max_parent_chunk_length:
                chunked_documents.append(parent_chunk)

        for parent_chunk in parent_chunks:
            child_chunks = DEFAULT_TEXT_SPLITTER.create_documents(
                [parent_chunk.page_content],
                metadatas=[parent_chunk.metadata],
            )
            for child_chunk in child_chunks:
                # 未发生进一步切分时，不重复写入与父块完全相同的内容。
                if child_chunk.page_content == parent_chunk.page_content:
                    continue

                child_metadata = deepcopy(parent_chunk.metadata)
                child_metadata["unique_id"] = make_text_id(child_chunk.page_content)
                child_metadata["parent_id"] = parent_chunk.metadata["unique_id"]
                chunked_documents.append(
                    Document(
                        page_content=child_chunk.page_content,
                        metadata=child_metadata,
                    )
                )

    return chunked_documents


def request_semantic_chunks(
    text: str,
    group_size: int,
    timeout: float = CONFIG.request_timeout_seconds,
) -> list[str]:
    """调用本地语义切分服务；失败时降级为返回整段文本。"""
    payload = {"text": text, "group_size": group_size}
    try:
        response = requests.post(
            SEMANTIC_CHUNKS_API_URL,
            json=payload,
            timeout=timeout,
        )
        response.raise_for_status()
        chunks = response.json().get("chunks", [])
        return chunks if chunks else [text]
    except requests.RequestException:
        # 软失败可以避免文档处理流程因单次网络抖动被整体中断。
        return [text]


def split_by_markdown_headings(text: str) -> list[str]:
    """优先按三级标题切分，保留作者显式定义的章节边界。"""
    sections = [
        section.strip()
        for section in re.split(r"(?m)(?=^###\s)", text)
        if section.strip()
    ]
    return sections


def split_paragraphs(text: str) -> list[str]:
    """按空行切分段落，并剔除空白段。"""
    return [paragraph.strip() for paragraph in text.split("\n\n") if paragraph.strip()]


def merge_small_chunks(chunks: list[str], min_chunk_length: int) -> list[str]:
    """合并过短 chunk，避免产生过碎的召回单元。"""
    merged: list[str] = []
    buffer = ""

    for chunk in chunks:
        candidate = chunk if not buffer else f"{buffer}\n\n{chunk}"
        if len(candidate) < min_chunk_length:
            buffer = candidate
            continue

        merged.append(candidate)
        buffer = ""

    if buffer:
        if merged:
            merged[-1] = f"{merged[-1]}\n\n{buffer}"
        else:
            merged.append(buffer)

    return merged


def semantic_chunk_paragraphs(
    paragraphs: list[str],
    group_size: int,
    embedding_model: SentenceTransformer,
    min_chunk_length: int,
) -> list[str]:
    """基于相邻段落相似度切分，并保持原文顺序不变。"""
    if len(paragraphs) <= group_size:
        return paragraphs

    target_group_count = max(1, math.ceil(len(paragraphs) / group_size))
    if target_group_count == 1:
        return ["\n\n".join(paragraphs)]

    embeddings = embedding_model.encode(paragraphs, normalize_embeddings=True)
    # 只比较相邻段落，保证结果仍然是连续文本块，而不是主题聚类后的重排结果。
    adjacent_scores = [
        (float(embeddings[index] @ embeddings[index + 1]), index)
        for index in range(len(paragraphs) - 1)
    ]

    # 相似度越低越可能是语义边界，按目标分组数选出切分点。
    boundary_count = min(target_group_count - 1, len(adjacent_scores))
    boundary_indices = {
        index
        for _, index in sorted(adjacent_scores, key=lambda item: item[0])[
            :boundary_count
        ]
    }

    chunks: list[str] = []
    start_index = 0
    for index in range(len(paragraphs) - 1):
        if index not in boundary_indices:
            continue
        chunks.append("\n\n".join(paragraphs[start_index : index + 1]))
        start_index = index + 1

    chunks.append("\n\n".join(paragraphs[start_index:]))
    return merge_small_chunks(chunks, min_chunk_length=min_chunk_length)


def ensure_embedding_model_path() -> Path:
    """从 ModelScope 拉取嵌入模型，并统一缓存到项目根目录下的 models/。"""
    local_model_dir = MODELS_DIR / EMBEDDING_MODEL_ID
    if (local_model_dir / "config.json").is_file():
        return local_model_dir

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = snapshot_download(
        EMBEDDING_MODEL_ID,
        cache_dir=str(MODELS_DIR),
    )
    return Path(model_path)


@lru_cache(maxsize=1)
def get_embedding_model() -> "SentenceTransformer":
    """懒加载并缓存嵌入模型，避免重复初始化造成额外开销。"""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = ensure_embedding_model_path()
    return SentenceTransformer(str(model_path), device=device)


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SemanticChunksRequest(BaseModel):
    """语义切分接口请求体。"""

    text: str
    group_size: int = Field(default=5, ge=1)


class SemanticChunksResponse(BaseModel):
    """语义切分接口响应体。"""

    chunks: list[str]


@app.post("/v1/semantic-chunks", response_model=SemanticChunksResponse)
def create_semantic_chunks(
    request: SemanticChunksRequest,
) -> SemanticChunksResponse:
    """将输入文本切分为若干连续且语义相对完整的文本块。"""
    if len(request.text) <= CONFIG.min_text_length:
        return SemanticChunksResponse(chunks=[request.text])

    heading_sections = split_by_markdown_headings(request.text)
    if len(heading_sections) > 1:
        return SemanticChunksResponse(chunks=heading_sections)

    paragraphs = split_paragraphs(request.text)
    if not paragraphs:
        return SemanticChunksResponse(chunks=[request.text])

    # 段落数本身已经不多时，直接返回，避免无意义的模型推理与切分噪声。
    if len(paragraphs) <= request.group_size:
        return SemanticChunksResponse(chunks=paragraphs)

    try:
        chunks = semantic_chunk_paragraphs(
            paragraphs=paragraphs,
            group_size=request.group_size,
            embedding_model=get_embedding_model(),
            min_chunk_length=CONFIG.min_chunk_length,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Semantic chunking failed: {exc}"
        ) from exc

    return SemanticChunksResponse(chunks=chunks)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=6000, workers=1)
