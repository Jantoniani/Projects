from src.events import record_event
from src.models import AgentRunState


def test_record_event_appends_to_state() -> None:
    state = AgentRunState(user_message="Find AI news")

    event = record_event(
        state,
        "run_started",
        "start",
        "Run started.",
        progress_percent=5,
        data={"example": True},
    )

    assert event.event_type == "run_started"
    assert len(state.events) == 1
    assert state.events[0].data == {"example": True}
