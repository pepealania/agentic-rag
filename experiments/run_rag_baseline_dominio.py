import csv
import json
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rag_baseline_dominio import RAGBaseline, load_domain_config
from agentic_rag.domain_corpus import (
    load_domain_documents,
    load_or_build_domain_vector_store,
)
from agentic_rag.hybrid_retrieval import extract_employee_ids
from experiments.domain_qa_helpers import (
    calculate_expected_evidence_metrics,
    evaluate_answer_accuracy,
)


def load_jsonl(path: Path) -> list[dict]:
    records = []

    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue

            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected a JSON object in {path}:{line_number}"
                )

            records.append(record)

    return records


def main() -> None:
    config = load_domain_config()
    corpus_dir = ROOT / config["paths"]["raw_data"]
    questions_path = ROOT / config["evaluation"]["questions_path"]
    output_dir = ROOT / config["paths"]["outputs"]

    if not corpus_dir.is_dir():
        raise FileNotFoundError(
            f"Domain corpus directory does not exist: {corpus_dir}"
        )

    if not questions_path.is_file():
        raise FileNotFoundError(
            f"Domain questions file does not exist: {questions_path}"
        )

    questions = load_jsonl(questions_path)
    if not questions:
        raise ValueError(f"No evaluation questions found in {questions_path}")

    corpus_documents = load_domain_documents(corpus_dir)
    vector_store = load_or_build_domain_vector_store(
        corpus_documents,
        config,
        ROOT / config["paths"]["processed_data"] / "retrieval_bundle",
    )
    rag = RAGBaseline(
        config,
        vector_store=vector_store,
        documents=corpus_documents,
    )
    documents = rag.documents
    print(f"Documents: {len(documents)}")

    chunks = rag.build_chunks()
    print(f"Chunks: {len(chunks)}")

    rag.build_index()
    print("Index ready.")

    results = []
    for question in questions:
        rag.llm_tracker.reset()
        employee_filter_ids = extract_employee_ids(
            question["question"],
            question.get("employee_id"),
        )
        result = rag.run(
            question["question_id"],
            question["question"],
            employee_filter_ids=employee_filter_ids or None,
        )
        result["reference_answer"] = question.get("reference_answer", "")
        result["expected_evidence_ids"] = question.get(
            "expected_evidence_ids", []
        )
        result["scenario"] = question.get("scenario", "")
        result["retrieval_mode"] = rag.search_mode
        result["retrieval_index_id"] = rag.vector_store.index_id
        result["retrieval_attempts"] = 1
        result["employee_filter_ids"] = (
            list(employee_filter_ids)
            if rag.filter_by_employee
            else []
        )
        result.update(
            calculate_expected_evidence_metrics(
                result["expected_evidence_ids"],
                result["retrieved_documents"],
            )
        )

        evaluation_start = time.perf_counter()
        try:
            accuracy_result = evaluate_answer_accuracy(
                rag.client,
                rag.model_name,
                question,
                result.get("answer", ""),
                llm_tracker=rag.llm_tracker,
            )
        except Exception as exc:
            accuracy_result = {
                "exactitud_respuesta": None,
                "puntuacion_semantica_respuesta": None,
                "estado_evaluacion_respuesta": "ERROR",
                "justificacion_exactitud": "",
                "error_evaluacion_exactitud": (
                    f"{type(exc).__name__}: {exc}"
                ),
            }
            print(
                f"Error evaluando {question['question_id']}: "
                f"{type(exc).__name__}: {exc}"
            )
        result.update(accuracy_result)
        result["llm_metrics"] = rag.llm_tracker.snapshot()
        result["workflow_retry_count"] = 0
        result["latencia_evaluacion_exactitud_segundos"] = (
            time.perf_counter() - evaluation_start
        )
        results.append(result)

        print(
            question["question_id"],
            "|",
            result["json_valid"],
            "|",
            result["citation_validity"],
            "|",
            result["expected_evidence_f1"],
            "|",
            result["exactitud_respuesta"],
            "|",
            result["latency_seconds"],
        )

    evaluated_answers = [
        result["exactitud_respuesta"]
        for result in results
        if result["exactitud_respuesta"] is not None
    ]
    if evaluated_answers:
        accuracy = sum(evaluated_answers) / len(evaluated_answers)
        print(
            "Exactitud de respuesta:",
            f"{accuracy:.1%} ({len(evaluated_answers)} respuestas evaluadas)",
        )
    else:
        print("Exactitud de respuesta: no disponible (sin evaluaciones válidas)")

    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "results.json"
    with json_path.open("w", encoding="utf-8") as output_file:
        json.dump(results, output_file, ensure_ascii=False, indent=2)

    csv_path = output_dir / "results.csv"
    fieldnames = list(dict.fromkeys(
        key for result in results for key in result
    ))
    with csv_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    key: json.dumps(value, ensure_ascii=False)
                    if isinstance(value, (dict, list))
                    else value
                    for key, value in result.items()
                }
            )

    print(f"Results JSON: {json_path}")
    print(f"Results CSV: {csv_path}")


if __name__ == "__main__":
    main()