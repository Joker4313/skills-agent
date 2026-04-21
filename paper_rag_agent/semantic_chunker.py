"""Semantic chunking: rules -> embedding -> clustering -> post-process."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence


class SemanticChunker:
    """论文文本语义切分器。"""

    def __init__(
        self,
        *,
        short_text_threshold: int = 256,
        group_size: int = 4,
        min_chunk_size: int = 50,
        m3e_model_name: str = "moka-ai/m3e-base",
    ) -> None:
        self._short_text_threshold = max(1, short_text_threshold)
        self._group_size = max(1, group_size)
        self._min_chunk_size = max(1, min_chunk_size)
        self._m3e_model_name = m3e_model_name
        self._encoder = None
        self._heading_pattern = re.compile(r"(?m)^###\s+.*$")

    def split_text(self, text: str) -> list[str]:
        """按 A~E 组合策略切分文本。"""
        cleaned = text.strip()
        if not cleaned:
            return []

        # 步骤 A：短文本直接返回，避免不必要计算。
        if len(cleaned) <= self._short_text_threshold:
            return [cleaned]

        # 步骤 B：优先按 Markdown 三级标题硬切分。
        heading_chunks = self._split_by_markdown_heading(cleaned)
        if len(heading_chunks) > 1:
            return self._merge_small_chunks(heading_chunks)

        # 步骤 C：按段落基础切分，段落数量少时直接返回。
        paragraphs = [part.strip() for part in cleaned.split("\n\n") if part.strip()]
        if len(paragraphs) < self._group_size:
            return self._merge_small_chunks(paragraphs or [cleaned])

        # 步骤 D：段落较多时做语义聚类后拼接。
        clustered_chunks = self._cluster_and_merge(paragraphs)

        # 步骤 E：合并过短碎片，保证上下文完整性。
        return self._merge_small_chunks(clustered_chunks)

    def _split_by_markdown_heading(self, text: str) -> list[str]:
        matches = list(self._heading_pattern.finditer(text))
        if not matches:
            return []

        chunks: list[str] = []
        prefix = text[: matches[0].start()].strip()
        for index, match in enumerate(matches):
            start = match.start()
            end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

        # 将标题前导内容拼接回首块，保留上下文。
        if prefix:
            if chunks:
                chunks[0] = f"{prefix}\n\n{chunks[0]}"
            else:
                chunks.append(prefix)
        return chunks

    def _cluster_and_merge(self, paragraphs: list[str]) -> list[str]:
        n_clusters = math.ceil(len(paragraphs) / self._group_size)
        if n_clusters <= 1:
            return ["\n\n".join(paragraphs)]

        vectors = self._embed(paragraphs)
        labels = self._cluster_labels(vectors, n_clusters)

        try:
            import pandas as pd
        except ImportError as exc:
            raise RuntimeError("缺少 pandas，请先安装依赖后再使用语义聚类切分。") from exc

        frame = pd.DataFrame({"label": labels, "paragraph": paragraphs})
        grouped = frame.groupby("label", sort=False)["paragraph"].apply(
            lambda series: "\n\n".join(series.tolist())
        )
        return grouped.tolist()

    def _embed(self, paragraphs: list[str]) -> Sequence[Sequence[float]]:
        encoder = self._get_encoder()
        # M3E 模型将段落编码为稠密向量，供后续层次聚类使用。
        return encoder.encode(paragraphs, normalize_embeddings=True)

    def _get_encoder(self):
        if self._encoder is not None:
            return self._encoder
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "缺少 sentence-transformers，请先安装依赖后再使用语义聚类切分。"
            ) from exc
        self._encoder = SentenceTransformer(self._m3e_model_name)
        return self._encoder

    @staticmethod
    def _cluster_labels(vectors: Sequence[Sequence[float]], n_clusters: int) -> list[int]:
        try:
            from sklearn.cluster import AgglomerativeClustering
        except ImportError as exc:
            raise RuntimeError("缺少 scikit-learn，请先安装依赖后再使用语义聚类切分。") from exc

        # 兼容不同 sklearn 版本：新版本使用 metric，老版本使用 affinity。
        try:
            clusterer = AgglomerativeClustering(
                n_clusters=n_clusters,
                metric="cosine",
                linkage="average",
            )
        except TypeError:
            clusterer = AgglomerativeClustering(
                n_clusters=n_clusters,
                affinity="cosine",
                linkage="average",
            )
        return clusterer.fit_predict(vectors).tolist()

    def _merge_small_chunks(self, chunks: list[str]) -> list[str]:
        merged: list[str] = []
        for chunk in chunks:
            content = chunk.strip()
            if not content:
                continue
            if len(content) < self._min_chunk_size and merged:
                merged[-1] = f"{merged[-1]}\n\n{content}"
                continue
            merged.append(content)
        return merged

