from types import SimpleNamespace

from agentic_rag.llm_metrics import LLMCallTracker


def test_tracker_separates_answer_and_evaluation_usage():
    tracker = LLMCallTracker()
    answer_response = SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=12,
            completion_tokens=5,
            total_tokens=17,
        )
    )
    evaluation_response = SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=20,
            completion_tokens=3,
            total_tokens=23,
        )
    )

    tracker.track("generation", lambda: answer_response)
    tracker.track("evaluation", lambda: evaluation_response)
    metrics = tracker.snapshot()

    assert metrics["calls"] == 2
    assert metrics["total_tokens"] == 40
    assert metrics["evaluation_calls"] == 1
    assert metrics["evaluation_total_tokens"] == 23


def test_tracker_records_failed_call_before_reraising():
    tracker = LLMCallTracker()

    def fail():
        raise RuntimeError("request failed")

    try:
        tracker.track("generation", fail)
    except RuntimeError as error:
        assert str(error) == "request failed"
    else:
        raise AssertionError("Expected the request error to propagate.")

    metrics = tracker.snapshot()
    assert metrics["calls"] == 1
    assert metrics["failed_calls"] == 1
