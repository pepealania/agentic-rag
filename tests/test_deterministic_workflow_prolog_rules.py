import shutil

import pytest

from agentic_rag.deterministic_workflow_prolog_rules import (
    DeterministicWorkflowPrologRules,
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
