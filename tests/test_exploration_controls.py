from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
import pytest

from evals.swebench.models import SWEInstance
from evals.swebench.runner import target_test_commands
from tacoagent.graph.actor_context import compact_actor_messages
from tacoagent.graph.exploration import ExplorationGuard
from tacoagent.graph.repo_probe import _detect_test_commands
from tacoagent.tools import build_structured_tools


def test_budget_transitions():
    guard = ExplorationGuard()
    assert guard.observe([], 64, 100) is None
    assert guard.observe([], 65, 100)[0] == "converge"
    assert guard.observe([], 79, 100) is None
    assert guard.observe([], 80, 100)[0] == "reserve"
    assert guard.reserved
    assert guard.observe([], 90, 100) is None


@pytest.mark.parametrize("name", ["file_read", "regex_search", "glob_search"])
def test_repeat_and_cooldown(name):
    guard = ExplorationGuard()
    calls = [{"name": name, "args": {"path": "a"}}]
    assert guard.observe(calls, 1, 100) is None
    assert guard.observe(calls, 2, 100)[0] == "repeat"
    assert guard.observe(calls, 3, 100) is None


def test_six_turns_without_edit():
    guard = ExplorationGuard()
    for i in range(5):
        assert guard.observe([], i, 100) is None
    assert guard.observe([], 6, 100)[0] == "no_edit"


def test_compaction_keeps_complete_latest_batch():
    head = [HumanMessage(content="head") for _ in range(3)]
    old = [AIMessage(content="old"), ToolMessage(content="x" * 60000, tool_call_id="old")]
    calls = [{"name": "file_read", "args": {}, "id": str(i)} for i in range(7)]
    latest = [AIMessage(content="", tool_calls=calls)] + [
        ToolMessage(content="data", tool_call_id=c["id"]) for c in calls
    ]
    result, stats = compact_actor_messages(head + old + latest)
    assert stats["after_tokens"] < stats["before_tokens"]
    assert result[:3] == head and result[4:] == latest


def test_glob_registry_and_sandbox(tmp_path):
    for filename in ("a.py", "src/b.py", "src/deep/c.py", ".git/private.py"):
        path = tmp_path / filename
        path.parent.mkdir(exist_ok=True, parents=True)
        path.touch()
    tool = next(t for t in build_structured_tools(tmp_path) if t.name == "glob_search")
    assert tool.invoke({"pattern": "**/*.py"}) == ["a.py", "src/b.py", "src/deep/c.py"]
    assert tool.invoke({"pattern": "*.py", "path": "src"}) == ["src/b.py"]
    assert tool.invoke({"limit": 1}) == ["a.py"]
    with pytest.raises(ValueError):
        tool.invoke({"path": ".."})


def test_django_local_and_hidden_tests(tmp_path):
    tests = tmp_path / "tests"
    suite = tests / "migrations"
    suite.mkdir(parents=True)
    (suite / "__init__.py").touch()
    (tests / "runtests.py").touch()
    (tmp_path / "django").mkdir()
    (tmp_path / "django/__init__.py").touch()
    module = suite / "test_loader.py"
    module.write_text("class Loader:\n    def test_existing(self): pass\n")
    prefix = "python tests/runtests.py --settings=test_sqlite --parallel=1"
    assert _detect_test_commands(tmp_path) == [prefix]

    def command(label):
        instance = SWEInstance("id", "django/django", "base", "issue", fail_to_pass=(label,))
        return target_test_commands(instance, tmp_path)

    assert command("test_existing (migrations.test_loader.Loader)") == [
        prefix + " migrations.test_loader.Loader.test_existing"
    ]
    assert command("test_hidden (migrations.test_loader.Loader)") == [prefix + " migrations.test_loader"]
    assert command("Migration directories without an __init__.py file are loaded.") == [prefix + " migrations"]
    assert command("unknown; echo bad") == []
