from langchain_core.messages import AIMessage
from langgraph.graph import StateGraph, START, END

from tacoagent.core.model import create_model, use_model_factory
from tacoagent.core.provider import ProviderClient, usage_event
from tacoagent.graph.state import TacoGraphState, pack_context, node_view


def test_context_partial_update_and_legacy_summary():
    graph = StateGraph(TacoGraphState)
    graph.add_node("compress", lambda _: pack_context({"context_summary": "new"}))
    graph.add_edge(START, "compress")
    graph.add_edge("compress", END)
    initial = pack_context({"history_summary": "old", "research_notes": "facts"})
    assert initial["context"]["context_summary"] == "old"
    result = graph.compile().invoke(initial)
    assert result["context"] == {"context_summary": "new", "research_notes": "facts"}
    assert "research_notes" not in result
    assert node_view(result)["research_notes"] == "facts"


def test_replay_without_api_key():
    class Replay:
        def invoke(self, messages):
            return AIMessage(content="ok", usage_metadata=dict(input_tokens=2, output_tokens=1, total_tokens=3))

        def stream(self, messages):
            yield self.invoke(messages)

    with use_model_factory(lambda *args, **kwargs: Replay()):
        assert next(create_model().stream([])).content == "ok"
        assert usage_event(ProviderClient().invoke([]), node="test")["total_tokens"] == 3
        with use_model_factory(lambda *args, **kwargs: None):
            assert create_model() is None
        assert isinstance(create_model(), Replay)
