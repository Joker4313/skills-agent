# Paper Analysis RAG Agent

This repository now contains an end-to-end paper analysis RAG pipeline:

- PDF parsing with `PyMuPDF`
- Chunking with `RecursiveCharacterTextSplitter`
- Vector indexing with `FAISS`
- Retrieval with FAISS similarity search
- Context-injected answer generation with a single model call
- Two-step orchestration (`retrieve -> answer`) with `LangGraph`

## Project Structure

- `paper_rag_agent/rag_service.py`: parse/chunk/index/retrieve core logic
- `paper_rag_agent/graph.py`: `retrieve -> answer` graph workflow
- `paper_rag_agent/cli.py`: interactive CLI logic
- `paper_rag_agent/container.py`: dependency assembly and settings
- `main.py`: CLI runner
- `skills/paper-rag/SKILL.md`: local skill definition for this repository

## Setup

1. Install dependencies:

```bash
uv sync
```

2. Configure environment variables in `.env`:

```env
QWEN_API_KEY=your_qwen_api_key_here
QWEN_MODEL_NAME=qwen-max
QWEN_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_MODEL_NAME=text-embedding-v3
```

## Run

```bash
uv run python main.py
```

Or provide the PDF path at startup:

```bash
uv run python main.py --pdf "E:/papers/your-paper.pdf"
```

If `--pdf` is omitted, the CLI will prompt `PDF path>` before entering chat.

Then ask questions directly:

```text
Summarize the method section and compare it with the baseline assumptions.
```
