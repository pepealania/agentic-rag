import pytest

from experiments.domain_qa_helpers import (
    normalize_answer_accuracy_judgment,
    paraphrase_question,
    select_qa_questions,
)


CASE_QUESTION_IDS = {
    "direct_answer": ("QAUD-02", "QAUD-04", "QAUD-40"),
    "analysis": ("QAUD-03", "QAUD-06", "QAUD-11"),
    "multihop": ("QAUD-01", "QAUD-05", "QAUD-08"),
}


def _questions():
    return [
        {
            "question_id": question_id,
            "question": f"Original question {question_id}?",
            "expected_evidence_ids": ["DOC-1", "DOC-2", "DOC-3"],
        }
        for question_ids in CASE_QUESTION_IDS.values()
        for question_id in question_ids
    ]


def test_selects_nine_curated_questions_in_diverse_cases():
    selected = select_qa_questions(_questions())

    assert len(selected) == 9
    assert [question["question_id"] for question in selected] == [
        question_id
        for question_ids in CASE_QUESTION_IDS.values()
        for question_id in question_ids
    ]
    assert [question["qa_case"] for question in selected] == [
        case_name
        for case_name, question_ids in CASE_QUESTION_IDS.items()
        for _ in question_ids
    ]


def test_requires_all_curated_questions():
    questions = [
        question
        for question in _questions()
        if question["question_id"] != "QAUD-08"
    ]

    with pytest.raises(ValueError, match="QAUD-08"):
        select_qa_questions(questions)


def test_paraphrases_are_question_specific_and_distinct():
    selected = select_qa_questions(_questions())
    paraphrases = [
        paraphrase_question(question)
        for question in selected
    ]

    assert len(set(paraphrases)) == len(paraphrases)
    assert all(
        paraphrase != question["question"]
        for question, paraphrase in zip(selected, paraphrases)
    )
    assert "EMP-AUD-002" in paraphrases[0]
    assert "EMP-AUD-004" in paraphrases[1]
    assert "EMP-AUD-040" in paraphrases[2]


def test_paraphrase_rejects_unknown_question():
    with pytest.raises(ValueError, match="No paraphrase is defined"):
        paraphrase_question({"question_id": "QAUD-999"})


def test_answer_accuracy_accepts_supported_semantic_match():
    result = normalize_answer_accuracy_judgment(
        {
            "answer_is_correct": True,
            "contains_contradictions": False,
            "semantic_score": 0.9,
            "reason": "La respuesta conserva los hechos esenciales.",
        }
    )

    assert result["exactitud_respuesta"] == 1
    assert result["estado_evaluacion_respuesta"] == "CORRECTA"
    assert result["puntuacion_semantica_respuesta"] == 0.9


@pytest.mark.parametrize(
    "judgment",
    [
        {
            "answer_is_correct": True,
            "contains_contradictions": False,
            "semantic_score": 0.79,
            "reason": "La respuesta omite un dato importante.",
        },
        {
            "answer_is_correct": True,
            "contains_contradictions": True,
            "semantic_score": 0.95,
            "reason": "La respuesta contradice la referencia.",
        },
    ],
)
def test_answer_accuracy_rejects_low_score_or_contradictions(judgment):
    result = normalize_answer_accuracy_judgment(judgment)

    assert result["exactitud_respuesta"] == 0
    assert result["estado_evaluacion_respuesta"] == "INCORRECTA"


def test_answer_accuracy_rejects_invalid_judge_output():
    with pytest.raises(ValueError, match="puntuación semántica"):
        normalize_answer_accuracy_judgment(
            {
                "answer_is_correct": True,
                "contains_contradictions": False,
                "semantic_score": 1.2,
                "reason": "Respuesta completa.",
            }
        )
