import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import main


class FakeModel:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = 0

    def invoke(self, prompt_messages, config):
        self.calls += 1
        if self.error:
            raise self.error
        return SimpleNamespace(content=self.result)


class ChatReliabilityTests(unittest.TestCase):
    def test_fallback_model_answers_when_primary_fails(self):
        primary = FakeModel(error=RuntimeError("temporary provider failure"))
        fallback = FakeModel(result="Verified answer.")

        with patch.object(
            main.app.state,
            "chat_models",
            [("gemini-3.1-flash-lite", primary), ("gemini-3.5-flash-lite", fallback)],
            create=True,
        ):
            answer = main.generate_answer(
                ["prompt"],
                "Question text",
                [],
                time.monotonic() + 10,
            )

        self.assertEqual(answer, "Verified answer.")
        self.assertEqual(primary.calls, 1)
        self.assertEqual(fallback.calls, 1)

    def test_primary_answer_does_not_call_fallback(self):
        primary = FakeModel(result="Primary answer.")
        fallback = FakeModel(result="Fallback answer.")

        with patch.object(
            main.app.state,
            "chat_models",
            [("gemini-3.1-flash-lite", primary), ("gemini-3.5-flash-lite", fallback)],
            create=True,
        ):
            answer = main.generate_answer(
                ["prompt"],
                "Question text",
                [],
                time.monotonic() + 10,
            )

        self.assertEqual(answer, "Primary answer.")
        self.assertEqual(primary.calls, 1)
        self.assertEqual(fallback.calls, 0)

    def test_failure_log_reason_redacts_user_text_and_google_key(self):
        error = RuntimeError(
            "Request failed for user question; key=AIzaSyExampleSecretValue"
        )

        reason = main.safe_exception_reason(error, ["user question"])

        self.assertNotIn("user question", reason)
        self.assertNotIn("AIza", reason)
        self.assertIn("[user content redacted]", reason)
        self.assertIn("[credential redacted]", reason)

    def test_first_stream_text_skips_whitespace_only_chunks(self):
        class StreamingModel:
            def stream(self, prompt_messages, config):
                yield SimpleNamespace(content="  \n")
                yield SimpleNamespace(content="Useful answer")

        iterator, text = main.first_stream_text(StreamingModel(), ["prompt"], {})

        self.assertEqual(text, "Useful answer")
        self.assertEqual(main.next_stream_text(iterator), None)


if __name__ == "__main__":
    unittest.main()
