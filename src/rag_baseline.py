"""
RAG Baseline
============

Simple deterministic Retrieval-Augmented Generation baseline.

Pipeline:

    Documents
        ↓
    Chunking
        ↓
    SentenceTransformer embeddings
        ↓
    FAISS cosine-similarity search
        ↓
    Top-K context
        ↓
    OpenAI-compatible LLM
        ↓
    Structured JSON answer

Designed to run both locally and in Google Colab.

The LLM API key is read from:

    OPENAI_API_KEY

No API key is hard-coded in this module.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import faiss
from openai import OpenAI

from agentic_rag.chunking import chunk_document_by_words
from agentic_rag.citations import calculate_citation_validity
from agentic_rag.domain_corpus import (
    chunk_domain_documents,
    load_domain_documents,
)
from agentic_rag.embeddings import EmbeddingModel
from agentic_rag.llm_metrics import LLMCallTracker
from agentic_rag.retrieval import VectorStore
from agentic_rag.schemas import Chunk, Document


class RAGBaseline:
    """
    Minimal RAG baseline for comparison with Agentic RAG.

    Expected configuration structure:

        config["model"]["name"]
        config["model"]["base_url"]
        config["model"]["temperature"]
        config["model"]["max_tokens"]

        config["embeddings"]["name"]

        config["retrieval"]["top_k"]
        config["retrieval"]["chunk_size"]
        config["retrieval"]["chunk_overlap"]
        config["retrieval"]["search_mode"]
        config["retrieval"]["filter_by_employee"]
    """

    def __init__(
        self,
        config: dict[str, Any],
        vector_store: VectorStore | None = None,
        documents: list[dict[str, Any]] | None = None,
    ) -> None:
        """Initialize the baseline RAG system."""

        if not isinstance(config, dict):
            raise TypeError(
                "config must be a dictionary."
            )

        self.config = config

        # ----------------------------------------------------
        # MODEL CONFIGURATION
        # ----------------------------------------------------

        model_config = config.get("model", {})

        self.model_name = model_config.get(
            "name",
            "gpt-4o-mini",
        )

        self.base_url = model_config.get(
            "base_url",
            "https://api.openai.com/v1",
        )

        self.temperature = float(
            model_config.get(
                "temperature",
                0.0,
            )
        )

        self.max_tokens = int(
            model_config.get(
                "max_tokens",
                1024,
            )
        )

        # ----------------------------------------------------
        # RETRIEVAL CONFIGURATION
        # ----------------------------------------------------

        retrieval_config = config.get(
            "retrieval",
            {},
        )

        self.top_k = int(
            retrieval_config.get(
                "top_k",
                5,
            )
        )

        self.chunk_size = int(
            retrieval_config.get(
                "chunk_size",
                500,
            )
        )

        self.chunk_overlap = int(
            retrieval_config.get(
                "chunk_overlap",
                50,
            )
        )
        self.search_mode = retrieval_config.get(
            "search_mode",
            "dense",
        )
        self.filter_by_employee = bool(
            retrieval_config.get(
                "filter_by_employee",
                False,
            )
        )

        if self.search_mode not in {"dense", "bm25", "hybrid"}:
            raise ValueError(
                "retrieval.search_mode must be one of: "
                "dense, bm25, hybrid."
            )

        if self.top_k <= 0:
            raise ValueError(
                "retrieval.top_k must be greater than zero."
            )

        if self.chunk_size <= 0:
            raise ValueError(
                "retrieval.chunk_size must be greater than zero."
            )

        if self.chunk_overlap < 0:
            raise ValueError(
                "retrieval.chunk_overlap cannot be negative."
            )

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                "retrieval.chunk_overlap must be smaller "
                "than retrieval.chunk_size."
            )

        # ----------------------------------------------------
        # EMBEDDING CONFIGURATION
        # ----------------------------------------------------

        embedding_config = config.get(
            "embeddings",
            {},
        )

        self.embedding_model_name = embedding_config.get(
            "name",
            "sentence-transformers/all-MiniLM-L6-v2",
        )

        # ----------------------------------------------------
        # OPENAI CLIENT
        # ----------------------------------------------------

        api_key = os.environ.get(
            "OPENAI_API_KEY"
        )

        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not configured. "
                "In Google Colab, run:\n\n"
                "from getpass import getpass\n"
                "import os\n\n"
                "os.environ['OPENAI_API_KEY'] = "
                "getpass('Enter your OPENAI_API_KEY: ')\n"
            )

        self.client = OpenAI(
            api_key=api_key,
            base_url=self.base_url,
        )
        self.llm_tracker = LLMCallTracker()

        # ----------------------------------------------------
        # EMBEDDING MODEL
        # ----------------------------------------------------

        if vector_store is not None and (
            vector_store.search_mode != self.search_mode
            or vector_store.filter_by_employee != self.filter_by_employee
        ):
            raise ValueError(
                "Injected vector store settings do not match retrieval config."
            )
        self.embedding_model = (
            vector_store.embedding_model
            if vector_store is not None
            else EmbeddingModel(self.embedding_model_name)
        )
        self.vector_store = vector_store or VectorStore(
            self.embedding_model,
            search_mode=self.search_mode,
            filter_by_employee=self.filter_by_employee,
        )

        # ----------------------------------------------------
        # RAG STATE
        # ----------------------------------------------------

        self.documents = list(documents or [])
        self.chunks: list[dict[str, Any]] = []
        self.chunk_documents: list[Chunk] = []
        self.index: faiss.Index | None = None
        self.bm25_index = None

    # ========================================================
    # DOCUMENT LOADING
    # ========================================================

    def load_documents(
        self,
        path: str | os.PathLike,
    ) -> list[dict[str, Any]]:
        """
        Load all JSONL documents recursively from a directory.

        Each JSONL line must contain at least:

            {
                "document_id": "...",
                "content": "..."
            }
        """

        root_path = Path(path)
        if root_path.exists() and not root_path.is_dir():
            raise NotADirectoryError(f"Expected a directory: {root_path}")
        self.documents = load_domain_documents(root_path)
        return self.documents

    # ========================================================
    # CHUNKING
    # ========================================================

    def chunk_text(
        self,
        text: str,
        chunk_size: int = 500,
        overlap: int = 50,
    ) -> list[str]:
        """
        Split text into overlapping word-based chunks.
        """

        document = Document(
            document_id="chunk_text",
            source="",
            text=str(text),
        )
        return [
            chunk.text
            for chunk in chunk_document_by_words(
                document,
                chunk_size=chunk_size,
                chunk_overlap=overlap,
            )
        ]

    def build_chunks(
        self,
    ) -> list[dict[str, Any]]:
        """
        Build chunks from loaded documents.
        """

        if not self.documents:
            raise RuntimeError(
                "No documents loaded. "
                "Call load_documents() first."
            )

        self.chunk_documents = chunk_domain_documents(
            self.documents,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        metadata_by_document_id = {
            document["document_id"]: document
            for document in self.documents
        }
        self.chunks = [
            {
                "document_id": chunk.document_id,
                "chunk_id": chunk.chunk_id,
                "chunk_index": chunk.chunk_index,
                "content": chunk.text,
                "metadata": metadata_by_document_id[chunk.document_id],
            }
            for chunk in self.chunk_documents
        ]

        if not self.chunks:
            raise RuntimeError(
                "Chunking produced zero chunks."
            )

        return self.chunks

    # ========================================================
    # VECTOR INDEX
    # ========================================================

    def build_index(
        self,
    ) -> faiss.Index:
        """
        Build a FAISS inner-product index.

        Embeddings are normalized, so inner product is
        equivalent to cosine similarity.
        """

        if not self.chunks:
            raise RuntimeError(
                "No chunks available. "
                "Call build_chunks() first."
            )

        if self.vector_store.index is None:
            self.vector_store.build(self.chunk_documents)
        elif self.vector_store.chunks != self.chunk_documents:
            raise RuntimeError(
                "Injected vector store chunks do not match the baseline corpus."
            )
        self.index = self.vector_store.index
        self.bm25_index = self.vector_store.bm25_index
        if self.index is None:
            raise RuntimeError("Vector store did not build a FAISS index.")

        return self.index

    # ========================================================
    # RETRIEVAL
    # ========================================================

    def retrieve(
        self,
        query: str,
        employee_filter_ids: tuple[str, ...] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve the top-K most relevant chunks.
        """

        if not query or not query.strip():
            raise ValueError(
                "Query cannot be empty."
            )

        if self.index is None:
            raise RuntimeError(
                "FAISS index has not been built. "
                "Call build_index() first."
            )

        if not self.chunks:
            return []

        retrieved_chunks = self.vector_store.search(
            query,
            top_k=self.top_k,
            employee_filter_ids=employee_filter_ids,
        )

        chunks_by_position = {
            (chunk["document_id"], chunk["chunk_index"]): chunk
            for chunk in self.chunks
        }
        results: list[dict[str, Any]] = []
        for retrieved_chunk in retrieved_chunks:
            chunk = chunks_by_position[
                (retrieved_chunk.document_id, retrieved_chunk.chunk_index)
            ].copy()
            chunk["score"] = retrieved_chunk.score
            results.append(
                chunk
            )

        return results

    # ========================================================
    # PROMPT
    # ========================================================

    def build_prompt(
        self,
        question: str,
        retrieved: list[dict[str, Any]],
    ) -> str:
        """
        Build the grounded generation prompt.
        """

        if not retrieved:
            evidence_text = (
                "NO EVIDENCE WAS RETRIEVED."
            )

        else:
            evidence_blocks = []

            for item in retrieved:

                evidence_blocks.append(
                    "\n".join(
                        [
                            (
                                f"DOCUMENT_ID: "
                                f"{item['document_id']}"
                            ),
                            (
                                f"CHUNK_ID: "
                                f"{item['chunk_id']}"
                            ),
                            (
                                f"SCORE: "
                                f"{item['score']:.6f}"
                            ),
                            "",
                            "CONTENT:",
                            item["content"],
                        ]
                    )
                )

            evidence_text = "\n\n".join(
                evidence_blocks
            )

        return f"""
Eres un sistema de análisis documental.

Responde usando la evidencia disponible y haz la mejor
respuesta posible cuando la evidencia sea parcial o incompleta.

REGLAS:

1. Usa la evidencia proporcionada como base principal.
2. Si la evidencia no es completa, responde con la
   mejor inferencia razonable y no te quedes bloqueado.
3. No inventes información que no aparezca en la evidencia,
   pero sí prioriza una respuesta útil y completa sobre
   la abstención cuando la evidencia permite una aproximación.
4. Si usas una cita, utiliza únicamente los DOCUMENT_ID y
   CHUNK_ID presentes en la evidencia.
5. Responde en español.
6. Devuelve exclusivamente JSON válido.
7. No incluyas markdown.
8. No incluyas texto antes o después del JSON.

Pregunta:
{question}

Evidencia:
{evidence_text}

Formato obligatorio:

{{
  "answer": "respuesta en español",
  "citations": [
    {{
      "document_id": "DOC-XXX",
      "chunk_id": "DOC-XXX_chunk_0000"
    }}
  ],
  "abstained": false
}}
""".strip()

    # ========================================================
    # GENERATION
    # ========================================================

    def generate(
        self,
        question: str,
        retrieved: list[dict[str, Any]],
    ) -> tuple[str, float]:
        """
        Generate an answer using the configured
        OpenAI-compatible model.

        Returns:
            (raw_response, generation_latency)
        """

        prompt = self.build_prompt(
            question,
            retrieved,
        )

        start = time.perf_counter()

        response = self.llm_tracker.track(
            "generation",
            lambda: self.client.chat.completions.create(
                model=self.model_name,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a grounded document "
                            "analysis system. "
                            "Return only valid JSON."
                        ),
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
            ),
        )

        latency = (
            time.perf_counter() - start
        )

        if not response.choices:
            raise RuntimeError(
                "The model returned no choices."
            )

        raw = response.choices[
            0
        ].message.content

        if raw is None:
            raise RuntimeError(
                "The model returned empty content."
            )

        return raw, latency

    # ========================================================
    # RESPONSE PARSING
    # ========================================================

    def parse_response(
        self,
        raw: str,
    ) -> dict[str, Any]:
        """
        Parse model JSON output.

        Handles ordinary JSON and common markdown
        code-fence wrapping.
        """

        if not isinstance(raw, str):
            raise TypeError(
                "Model response must be a string."
            )

        text = raw.strip()

        if not text:
            raise ValueError(
                "Model returned an empty response."
            )

        # Remove markdown code fences.
        if text.startswith("```"):
            lines = text.splitlines()

            if lines:
                lines = lines[1:]

            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]

            text = "\n".join(
                lines
            ).strip()

        # First attempt: direct JSON.
        try:
            parsed = json.loads(
                text
            )
        except json.JSONDecodeError:

            # Fallback: locate the outermost JSON object.
            start = text.find("{")
            end = text.rfind("}")

            if start < 0 or end <= start:
                raise ValueError(
                    "Model response does not contain "
                    "a valid JSON object."
                )

            parsed = json.loads(
                text[start : end + 1]
            )

        if not isinstance(
            parsed,
            dict,
        ):
            raise ValueError(
                "Parsed model response must be "
                "a JSON object."
            )

        return parsed

    # ========================================================
    # CITATION VALIDATION
    # ========================================================

    def validate_citations(
        self,
        response: dict[str, Any],
        retrieved: list[dict[str, Any]],
    ) -> float:
        """
        Calculate the proportion of citations that
        refer to actually retrieved chunks.

        Returns:
            float in [0, 1]
        """

        citations = response.get(
            "citations",
            [],
        )

        if not isinstance(
            citations,
            list,
        ):
            return 0.0

        return calculate_citation_validity(citations, retrieved)

    # ========================================================
    # FULL PIPELINE
    # ========================================================

    def run(
        self,
        question_id: str,
        question: str,
        employee_filter_ids: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        """
        Execute the complete baseline RAG pipeline.

        Returns a structured experiment result.
        """

        total_start = time.perf_counter()

        retrieval_start = time.perf_counter()

        try:
            retrieved = self.retrieve(
                question,
                employee_filter_ids=employee_filter_ids,
            )

            retrieval_latency = (
                time.perf_counter()
                - retrieval_start
            )

        except Exception as exc:

            total_latency = (
                time.perf_counter()
                - total_start
            )

            return {
                "question_id": question_id,
                "answer": "",
                "abstained": True,
                "json_valid": False,
                "citation_validity": 0.0,
                "latency_seconds": total_latency,
                "retrieval_latency_seconds": 0.0,
                "generation_latency_seconds": 0.0,
                "retrieved_documents": [],
                "error": (
                    f"Retrieval error: "
                    f"{type(exc).__name__}: {exc}"
                ),
            }

        # ----------------------------------------------------
        # GENERATION
        # ----------------------------------------------------

        try:

            raw_response, generation_latency = (
                self.generate(
                    question,
                    retrieved,
                )
            )

        except Exception as exc:

            total_latency = (
                time.perf_counter()
                - total_start
            )

            return {
                "question_id": question_id,
                "answer": "",
                "abstained": True,
                "json_valid": False,
                "citation_validity": 0.0,
                "latency_seconds": total_latency,
                "retrieval_latency_seconds": (
                    retrieval_latency
                ),
                "generation_latency_seconds": 0.0,
                "retrieved_documents": [
                    {
                        "document_id": x[
                            "document_id"
                        ],
                        "chunk_id": x[
                            "chunk_id"
                        ],
                        "score": x[
                            "score"
                        ],
                    }
                    for x in retrieved
                ],
                "error": (
                    f"Generation error: "
                    f"{type(exc).__name__}: {exc}"
                ),
            }

        # ----------------------------------------------------
        # PARSING + VALIDATION
        # ----------------------------------------------------

        try:

            parsed = self.parse_response(
                raw_response
            )

            json_valid = True

            citation_validity = (
                self.validate_citations(
                    parsed,
                    retrieved,
                )
            )

            answer = parsed.get(
                "answer",
                "",
            )

            abstained = bool(
                parsed.get(
                    "abstained",
                    False,
                )
            )

            # Deliberately avoid hard abstention in the weak-grounding
            # baseline. This makes the baseline more likely to answer
            # from partial evidence and exposes the hallucination flaw
            # of the non-agentic RAG design under insufficient context.
            if answer:
                abstained = False

            if not isinstance(
                answer,
                str,
            ):
                answer = str(
                    answer
                )

            error = None

        except Exception as exc:

            parsed = {}

            json_valid = False
            citation_validity = 0.0
            answer = raw_response
            abstained = False

            error = (
                f"Parse/validation error: "
                f"{type(exc).__name__}: {exc}"
            )

        # ----------------------------------------------------
        # FINAL RESULT
        # ----------------------------------------------------

        total_latency = (
            time.perf_counter()
            - total_start
        )

        return {
            "question_id": question_id,
            "answer": answer,
            "abstained": abstained,
            "json_valid": json_valid,
            "citation_validity": citation_validity,
            "latency_seconds": total_latency,
            "retrieval_latency_seconds": (
                retrieval_latency
            ),
            "generation_latency_seconds": (
                generation_latency
            ),
            "retrieved_documents": [
                {
                    "document_id": x[
                        "document_id"
                    ],
                    "chunk_id": x[
                        "chunk_id"
                    ],
                    "score": x[
                        "score"
                    ],
                }
                for x in retrieved
            ],
            "error": error,
        }
