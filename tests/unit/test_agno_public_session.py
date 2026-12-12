import copy
from pathlib import Path

import pytest
from agno.agent import Agent

from cs_copilot.agents import AgnoSession
from cs_copilot.agents.execution_binding import get_binding
from cs_copilot.agents.session_runs import ChatRunRecoveryError, store_chat_upload
from cs_copilot.workflows import TaskRecord, TaskStatus


def _task(chat, task_id):
    chat.run.add_task(
        TaskRecord(task_id=task_id, role="gtm_agent", profile="gtm-analysis", step="Map")
    )
    chat.run.transition_task(task_id, TaskStatus.RUNNING)
    get_binding(chat.agent).note_task_started("gtm_agent", task_id)


def test_native_session_reuses_agent_and_finalizes_success_failure_and_resume(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    agent = Agent(name="Reader", telemetry=False)
    with AgnoSession(agent, session_id="native") as chat:
        run_id = chat.run.layout.run_id
        with chat.turn() as current:
            assert current is agent
            assert current.session_id == chat.session_id
            _task(chat, "first")
            with pytest.raises(RuntimeError, match="already active"), chat.turn():
                pass
        with pytest.raises(InterruptedError), chat.turn():
            _task(chat, "second")
            raise InterruptedError
        snapshot = copy.deepcopy(agent.session_state)
        assert chat.run.refresh().tasks["first"].status is TaskStatus.COMPLETED
        assert chat.run.refresh().tasks["second"].status is TaskStatus.FAILED
    with pytest.raises(RuntimeError, match="closed"), chat.turn():
        pass
    fresh = Agent(name="Restored reader", telemetry=False)
    with AgnoSession(fresh, session_id="native", run_id=run_id) as resumed:
        assert resumed.run.layout.run_id == run_id
        assert resumed.run.refresh().tasks["first"].status is TaskStatus.COMPLETED
    with AgnoSession(Agent(telemetry=False), session_id="native", saved_state=snapshot) as restored:
        assert restored.run.layout.run_id == run_id
    with pytest.raises(ValueError, match="another session"):
        AgnoSession(Agent(telemetry=False), session_id="other", saved_state=snapshot)


def test_native_session_rejects_turn_overlap_and_preserves_off_mode(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    agent = Agent(name="Offline", telemetry=False)
    with AgnoSession(agent, session_id="local", mode="off") as chat:
        assert chat.run is None
        with pytest.raises(ValueError, match="Close the current"):
            AgnoSession(agent, session_id="local", mode="off")
        with chat.turn() as same:
            assert same is agent
            with pytest.raises(RuntimeError, match="Finish the active"):
                chat.close()


def test_reopen_reports_original_identity_for_unverifiable_direct_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with AgnoSession(Agent(telemetry=False), session_id="study") as chat:
        run_id = chat.run.layout.run_id
        filename, _ = store_chat_upload(
            chat.run, filename="study.csv", content=b"key,observation\n"
        )
        Path(filename).write_bytes(b"changed\n")
    agent = Agent(telemetry=False)
    with pytest.raises(ChatRunRecoveryError) as error:
        AgnoSession(agent, session_id="study", run_id=run_id)
    assert (error.value.session_id, error.value.run_id) == ("study", run_id)
    assert get_binding(agent) is None
