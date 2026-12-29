from __future__ import annotations

import tempfile
import unittest
from unittest.mock import patch

from tacoagent.core.runtime import RuntimeState
from tacoagent.graph.coordination import (
    DEFAULT_STEP_BUDGET,
    artifact_payload,
    assess_failure,
    build_plan_artifact,
    build_task_contract,
    escalation_note,
    retry_decision,
    step_budget,
    update_escalation,
)
from tacoagent.graph.routing import multi_agent_should_retry
from tacoagent.graph.verifier_node import verifier_node


class ArtifactHandshakeTests(unittest.TestCase):
    def test_artifact_versions_increment_and_hashes_follow_content(self) -> None:
        first = build_task_contract(
            None,
            objective="fix the widget",
            acceptance_criteria=["widget renders"],
            verification_commands=["pytest -q"],
        )
        second = build_task_contract(
            first,
            objective="fix the widget",
            acceptance_criteria=["widget renders", "no regression"],
            verification_commands=["pytest -q"],
        )
        repeat = build_task_contract(
            first,
            objective="fix the widget",
            acceptance_criteria=["widget renders", "no regression"],
            verification_commands=["pytest -q"],
        )
        self.assertEqual(first["version"], 1)
        self.assertEqual(second["version"], 2)
        self.assertEqual(repeat["version"], 2)
        self.assertEqual(second["hash"], repeat["hash"])
        self.assertNotEqual(first["hash"], second["hash"])
        self.assertEqual(artifact_payload(second)["acceptance_criteria"][1], "no regression")

    def test_plan_artifact_keeps_only_structured_steps(self) -> None:
        plan = build_plan_artifact(
            None,
            plan_summary="rewrite parser",
            todos=[{"id": "t1", "content": "edit parser", "status": "in_progress"}],
        )
        self.assertEqual(plan["kind"], "plan")
        self.assertEqual(plan["payload"]["steps"][0]["id"], "t1")


class FailureClassificationTests(unittest.TestCase):
    def test_environment_failure_is_never_retried(self) -> None:
        assessment = assess_failure(
            verification_status="blocked",
            results=[{
                "command": "pytest", "status": "blocked",
                "category": "environment_unavailable", "stderr": "No module named foo",
            }],
            required_commands=[],
            missing_required=False,
            required_passed=False,
            patch_changed=True,
        )
        self.assertEqual(assessment["failure_class"], "environment")
        decision = retry_decision(
            passed=False,
            failure_class="environment",
            repeats=1,
            escalation_level=0,
            attempts=1,
            max_attempts=3,
        )
        self.assertFalse(decision["should_retry"])
        self.assertEqual(decision["action"], "report_environment")

    def test_failure_class_follows_the_production_patch(self) -> None:
        failed_result = [{
            "command": "pytest", "status": "failed",
            "category": "command_failed", "stderr": "AssertionError: 1 != 2",
        }]
        with_patch = assess_failure(
            verification_status="failed",
            results=failed_result,
            required_commands=[],
            missing_required=False,
            required_passed=False,
            patch_changed=True,
        )
        without_patch = assess_failure(
            verification_status="failed",
            results=failed_result,
            required_commands=[],
            missing_required=False,
            required_passed=False,
            patch_changed=False,
        )
        self.assertEqual(with_patch["failure_class"], "implementation")
        self.assertEqual(without_patch["failure_class"], "plan")
        # 同一份证据必须得到同一个签名，才能被识别为“同一个错误反复发生”。
        again = assess_failure(
            verification_status="failed",
            results=list(failed_result),
            required_commands=[],
            missing_required=False,
            required_passed=False,
            patch_changed=True,
        )
        self.assertEqual(again["signature"], with_patch["signature"])

    def test_target_tests_missing_without_patch_is_a_plan_failure(self) -> None:
        assessment = assess_failure(
            verification_status="failed",
            results=[],
            required_commands=["pytest -q"],
            missing_required=True,
            required_passed=False,
            patch_changed=False,
        )
        self.assertEqual(assessment["failure_class"], "plan")

    def test_cannot_observe_success_is_a_criteria_failure(self) -> None:
        assessment = assess_failure(
            verification_status="not_verified",
            results=[],
            required_commands=[],
            missing_required=False,
            required_passed=False,
            patch_changed=True,
        )
        self.assertEqual(assessment["failure_class"], "criteria")


class EscalationTests(unittest.TestCase):
    def test_identical_signature_escalates_and_then_stops(self) -> None:
        repeats, escalation = update_escalation({}, "sig-a")
        self.assertEqual((repeats, escalation), (1, 0))
        repeats, escalation = update_escalation(
            {"failure_signature": "sig-a", "failure_repeats": repeats,
             "escalation_level": escalation},
            "sig-a",
        )
        self.assertEqual((repeats, escalation), (2, 1))
        strategy_change = retry_decision(
            passed=False, failure_class="implementation", repeats=repeats,
            escalation_level=escalation, attempts=2, max_attempts=5,
        )
        self.assertTrue(strategy_change["should_retry"])
        self.assertEqual(strategy_change["strategy"], "switch")
        repeats, escalation = update_escalation(
            {"failure_signature": "sig-a", "failure_repeats": repeats,
             "escalation_level": escalation},
            "sig-a",
        )
        stop = retry_decision(
            passed=False, failure_class="implementation", repeats=repeats,
            escalation_level=escalation, attempts=3, max_attempts=5,
        )
        self.assertFalse(stop["should_retry"])
        self.assertEqual(stop["action"], "escalate_to_user")

    def test_new_signature_resets_the_repeat_counter(self) -> None:
        repeats, escalation = update_escalation(
            {"failure_signature": "sig-a", "failure_repeats": 2, "escalation_level": 1},
            "sig-b",
        )
        self.assertEqual((repeats, escalation), (1, 1))

    def test_attempt_budget_stops_retrying(self) -> None:
        decision = retry_decision(
            passed=False, failure_class="implementation", repeats=1,
            escalation_level=0, attempts=3, max_attempts=3,
        )
        self.assertFalse(decision["should_retry"])
        self.assertEqual(decision["action"], "attempt_budget_exhausted")

    def test_escalation_note_forbids_repeating_the_instruction(self) -> None:
        note = escalation_note(
            failure_class="implementation", repeats=2, escalation_level=1,
            evidence="AssertionError: 1 != 2",
        )
        self.assertIn("Do not repeat the previous instruction", note)
        self.assertIn("AssertionError", note)


class StepBudgetTests(unittest.TestCase):
    def test_default_budget_and_override(self) -> None:
        self.assertEqual(step_budget({}), dict(DEFAULT_STEP_BUDGET))
        overridden = step_budget({"step_budget": {"max_specialist_calls": 2}})
        self.assertEqual(overridden["max_specialist_calls"], 2)
        self.assertEqual(
            overridden["max_step_seconds"], DEFAULT_STEP_BUDGET["max_step_seconds"]
        )


class VerifierCoordinationTests(unittest.TestCase):
    def _state(self, directory: str, **extra):
        return {"runtime": RuntimeState(directory), "attempts": 0, "max_attempts": 3, **extra}

    def test_verifier_publishes_verdict_and_stops_on_environment_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = self._state(directory, actor_verification_results=[{
                "command": "pytest", "ok": False, "status": "blocked",
                "category": "environment_unavailable", "exit_code": None,
                "stdout": "", "stderr": "No module named foo",
            }])
            with patch("tacoagent.graph.verifier_node.create_model") as create:
                result = verifier_node(state)

        create.assert_not_called()
        self.assertFalse(result["passed"])
        self.assertEqual(result["failure_class"], "environment")
        self.assertFalse(result["retry_decision"]["should_retry"])
        self.assertEqual(result["coordination_phase"], "stopped")
        self.assertEqual(result["verdict"]["kind"], "verdict")
        self.assertFalse(result["verdict"]["payload"]["passed"])
        self.assertIn("No module named foo", result["verdict"]["payload"]["evidence"])

    def test_verifier_escalates_an_identical_repeated_failure(self) -> None:
        result_payload = {
            "command": "pytest", "ok": False, "status": "failed",
            "category": "command_failed", "exit_code": 1,
            "stdout": "FAILED test_widget.py::test_w", "stderr": "",
        }
        with tempfile.TemporaryDirectory() as directory:
            with patch(
                "tacoagent.graph.verifier_node.inspect_workspace_patch",
                return_value={"production_files_changed": ["widget.py"]},
            ):
                first = verifier_node(self._state(directory, actor_verification_results=[result_payload]))
                second = verifier_node(self._state(
                    directory,
                    attempts=1,
                    actor_verification_results=[result_payload],
                    verdict=first["verdict"],
                    failure_signature=first["failure_signature"],
                    failure_repeats=first["failure_repeats"],
                    escalation_level=first["escalation_level"],
                ))

        self.assertEqual(first["failure_class"], "implementation")
        self.assertEqual(second["failure_repeats"], 2)
        self.assertEqual(second["escalation_level"], 1)
        self.assertEqual(second["retry_decision"]["strategy"], "switch")
        self.assertEqual(second["verdict"]["version"], 2)

    def test_verifier_input_excludes_the_implementer_self_report(self) -> None:
        captured: list[list] = []

        class FakeProviderClient:
            def __init__(self, **_kwargs) -> None:
                pass

            def invoke(self, messages):
                captured.append(list(messages))

                class Response:
                    content = (
                        '{"passed":true,"reason":"ok","checks":[],'
                        '"recommended_next_instruction":""}'
                    )

                return Response()

        with tempfile.TemporaryDirectory() as directory, patch(
            "tacoagent.graph.verifier_node.ProviderClient", FakeProviderClient
        ):
            result = verifier_node(self._state(
                directory,
                last_actor_summary="IMPLEMENTER SELF REPORT",
                verification_commands=["python -c \"print('ok')\""],
                task_contract={"kind": "task_contract", "payload": {"objective": "fix it"}},
            ))

        self.assertTrue(result["passed"])
        payload = captured[0][1].content
        self.assertNotIn("IMPLEMENTER SELF REPORT", payload)
        self.assertIn("task_contract", payload)
        self.assertEqual(result["coordination_phase"], "done")


class MultiAgentRetryRoutingTests(unittest.TestCase):
    def test_structured_decision_wins_over_legacy_fields(self) -> None:
        self.assertFalse(multi_agent_should_retry({
            "passed": False,
            "attempts": 1,
            "max_attempts": 3,
            "failure_class": "environment",
            "retry_decision": {"should_retry": False, "action": "report_environment"},
        }))
        self.assertTrue(multi_agent_should_retry({
            "passed": False,
            "attempts": 3,
            "max_attempts": 3,
            "retry_decision": {"should_retry": True, "action": "supervisor_retry"},
        }))

    def test_legacy_verdict_falls_back_to_attempt_routing(self) -> None:
        self.assertTrue(multi_agent_should_retry({"passed": False, "attempts": 1}))
        self.assertFalse(multi_agent_should_retry({"passed": False, "attempts": 3}))
        self.assertFalse(multi_agent_should_retry({"passed": True, "attempts": 1}))


if __name__ == "__main__":
    unittest.main()
