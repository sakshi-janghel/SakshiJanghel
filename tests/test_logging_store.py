from src.logging_store import DecisionLogStore


def test_decisions_reconcile_per_run(tmp_path):
    store = DecisionLogStore(tmp_path / "decisions.db")
    for i in range(2):
        store.log_decision({"decision_id":str(i), "run_id":"run-1", "timestamp":"2026-01-01T00:00:00Z",
                            "ticket_id":f"T{i}", "action_taken":"escalate"})
    assert store.count_for_run("run-1") == 2
