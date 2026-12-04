import shutil

import pytest

from agentic_rag.deterministic_workflow_prolog_rules import (
    DeterministicWorkflowPrologRules,
)


def test_normalized_fact_extraction_does_not_read_audit_scenario():
    rules = DeterministicWorkflowPrologRules.__new__(
        DeterministicWorkflowPrologRules
    )

    records = rules._derive_normalized_records(
        [
            {
                "document_id": "DOC-EVAL",
                "employee_id": "EMP-1",
                "evaluation_period": "2026-S1",
                "document_type": "evaluacion",
                "content": "La evaluación firmada por EVAL-1 asigna 4.5/5.",
                "source_metadata": {"audit_scenario": "calificaciones_discrepantes"},
            },
            {
                "document_id": "DOC-SYSTEM",
                "employee_id": "EMP-1",
                "evaluation_period": "2026-S1",
                "document_type": "registro_sistema",
                "content": "El sistema conserva una calificación de 2.5/5.",
                "source_metadata": {"audit_scenario": "etiqueta_sin_usar"},
            },
        ]
    )

    assert any(record["kind"] == "system_score" for record in records)
    assert any(
        record["kind"] == "evaluation" and record["score"] == 4.5
        for record in records
    )


@pytest.mark.skipif(
    shutil.which("swipl") is None,
    reason="SWI-Prolog is not installed in this environment.",
)
def test_progress_gap_is_reported_only_when_observed_is_below_expected():
    pytest.importorskip("pyswip")
    rules = DeterministicWorkflowPrologRules()

    result = rules.evaluate(
        [
            {
                "kind": "objective",
                "employee_id": "EMP-1",
                "period_id": "2026-Q1",
                "document_id": "DOC-OBJ-BELOW",
                "objective_id": "OBJ-1",
            },
            {
                "kind": "progress",
                "employee_id": "EMP-1",
                "period_id": "2026-Q1",
                "document_id": "DOC-BELOW",
                "objective_id": "OBJ-1",
                "expected_progress": 0.6,
                "observed_progress": 0.5,
            },
            {
                "kind": "objective",
                "employee_id": "EMP-1",
                "period_id": "2026-Q1",
                "document_id": "DOC-OBJ-EQUAL",
                "objective_id": "OBJ-2",
            },
            {
                "kind": "progress",
                "employee_id": "EMP-1",
                "period_id": "2026-Q1",
                "document_id": "DOC-EQUAL",
                "objective_id": "OBJ-2",
                "expected_progress": 0.5,
                "observed_progress": 0.5,
            },
            {
                "kind": "objective",
                "employee_id": "EMP-1",
                "period_id": "2026-Q1",
                "document_id": "DOC-OBJ-ABOVE",
                "objective_id": "OBJ-3",
            },
            {
                "kind": "progress",
                "employee_id": "EMP-1",
                "period_id": "2026-Q1",
                "document_id": "DOC-ABOVE",
                "objective_id": "OBJ-3",
                "expected_progress": 0.4,
                "observed_progress": 0.5,
            },
        ]
    )

    assert len(result["findings"]) == 1
    finding = result["findings"][0]
    assert finding["rule"].startswith("avance_inferior_al_esperado")
    assert finding["evidence_ids"] == ["DOC-OBJ-BELOW", "DOC-BELOW"]


@pytest.mark.skipif(
    shutil.which("swipl") is None,
    reason="SWI-Prolog is not installed in this environment.",
)
def test_evaluate_corpus_documents_ignores_audit_scenario_label():
    pytest.importorskip("pyswip")
    rules = DeterministicWorkflowPrologRules()

    result = rules.evaluate_corpus_documents(
        [
            {
                "document_id": "DOC-EVAL",
                "employee_id": "EMP-1",
                "evaluation_period": "2026-S1",
                "document_type": "evaluacion",
                "content": "La evaluación firmada por EVAL-1 asigna 4.5/5.",
                "source_metadata": {"audit_scenario": "calificaciones_discrepantes"},
            },
            {
                "document_id": "DOC-SYSTEM",
                "employee_id": "EMP-1",
                "evaluation_period": "2026-S1",
                "document_type": "registro_sistema",
                "content": "El sistema conserva una calificación de 2.5/5.",
                "source_metadata": {"audit_scenario": "etiqueta_sin_usar"},
            },
        ]
    )

    assert result["facts_loaded"] is True
    assert any(
        finding["rule_id"] == "calificacion_discrepante"
        for finding in result["results"]
    )
