import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tacoagent.core import model as model_module


class ModelFactoryTests(unittest.TestCase):
    def test_loads_key_and_model_from_dotenv(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory, ".env")
            env_file.write_text(
                "OPENAI_API_KEY=test-key\nOPENAI_MODEL=test-model\n"
                "OPENAI_BASE_URL=https://example.test/v1\n",
                encoding="utf-8",
            )
            captured = {}

            def fake_chat_openai(**kwargs):
                captured.update(kwargs)
                return kwargs

            with patch.dict(os.environ, {}, clear=True), patch.object(
                model_module, "ChatOpenAI", side_effect=fake_chat_openai
            ):
                result = model_module.create_model(dotenv_path=env_file, temperature=0)
            self.assertEqual(result["api_key"], "test-key")
            self.assertEqual(result["model"], "test-model")
            self.assertEqual(result["base_url"], "https://example.test/v1")
            self.assertEqual(result["temperature"], 0)

    def test_missing_key_has_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {}, clear=True
        ):
            env_file = Path(directory, ".env")
            env_file.write_text("OPENAI_MODEL=test-model\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing OPENAI_API_KEY"):
                model_module.create_model(dotenv_path=env_file)

    def test_iter_model_stream_emits_deltas_then_assembled_response(self) -> None:
        from langchain_core.messages import AIMessageChunk

        class StreamingModel:
            def stream(self, _messages):
                yield AIMessageChunk(content="Hel")
                yield AIMessageChunk(
                    content="lo",
                    tool_call_chunks=[
                        {"name": "file_read", "args": '{"file_path":', "id": "c1", "index": 0}
                    ],
                )
                yield AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {"name": None, "args": '"a.txt"}', "id": None, "index": 0}
                    ],
                    usage_metadata={
                        "input_tokens": 7,
                        "output_tokens": 2,
                        "total_tokens": 9,
                    },
                )

            def invoke(self, _messages):  # pragma: no cover - must not be used
                raise AssertionError("stream fallback should not run")

        events = list(model_module.iter_model_stream(StreamingModel(), []))
        self.assertEqual([kind for kind, _ in events], ["delta", "delta", "response"])
        self.assertEqual([value for kind, value in events if kind == "delta"], ["Hel", "lo"])
        response = next(value for kind, value in events if kind == "response")
        self.assertEqual(response.content, "Hello")
        self.assertEqual(
            response.tool_calls,
            [{"name": "file_read", "args": {"file_path": "a.txt"}, "id": "c1", "type": "tool_call"}],
        )
        self.assertEqual(response.usage_metadata["total_tokens"], 9)

    def test_iter_model_stream_falls_back_without_stream_support(self) -> None:
        from langchain_core.messages import AIMessage

        class PlainModel:
            def invoke(self, _messages):
                return AIMessage(content="plain")

        events = list(model_module.iter_model_stream(PlainModel(), []))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0][0], "response")
        self.assertEqual(events[0][1].content, "plain")


if __name__ == "__main__":
    unittest.main()
