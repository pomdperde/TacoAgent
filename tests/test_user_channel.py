import io
import time
import unittest

from tacoagent.core.user_channel import UserChannel


def _drain_until(channel: UserChannel, predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        channel.get(timeout=0.02)


class UserChannelTest(unittest.TestCase):
    def test_put_try_get_fifo(self) -> None:
        channel = UserChannel()
        channel.put("  first  ")
        channel.put("")
        channel.put("second")
        self.assertEqual(channel.try_get(), "first")
        self.assertEqual(channel.try_get(), "second")
        self.assertIsNone(channel.try_get())

    def test_get_timeout_returns_none(self) -> None:
        channel = UserChannel()
        self.assertIsNone(channel.get(timeout=0.05))

    def test_stdin_reader_delivers_lines_then_closes(self) -> None:
        channel = UserChannel()
        channel.start_stdin_reader(io.StringIO("hello\nworld\n"))
        got: list[str] = []
        deadline = time.monotonic() + 5
        while len(got) < 2 and time.monotonic() < deadline:
            item = channel.get(timeout=0.02)
            if item:
                got.append(item)
        self.assertEqual(got, ["hello", "world"])
        _drain_until(channel, lambda: channel.closed)
        self.assertTrue(channel.closed)
        self.assertIsNone(channel.get(timeout=0.01))


class SteerRoutingTest(unittest.TestCase):
    def test_take_steer_skips_slash_commands(self) -> None:
        from tacoagent.graph.actor_node import _take_steer

        channel = UserChannel()
        channel.put("/exit")
        channel.put("改用 SQLite 而不是 JSON")
        self.assertIsNone(_take_steer({"user_channel": channel}))
        self.assertEqual(_take_steer({"user_channel": channel}), "改用 SQLite 而不是 JSON")
        self.assertIsNone(_take_steer({}))
        self.assertIsNone(_take_steer({"user_channel": None}))

    def test_actor_route_replan_on_supersede(self) -> None:
        from tacoagent.workflow.single_agent_workflow import actor_route

        self.assertEqual(actor_route({"plan_superseded": True}), "replan")
        self.assertEqual(actor_route({}), "verify")


if __name__ == "__main__":
    unittest.main()
