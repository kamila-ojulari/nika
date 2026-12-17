import time
import unittest

from main import (
    SYSTEM_PROMPT,
    _run_web_search_with_deadline,
    _search_and_format,
    clean_text,
    format_docs,
    format_web_results,
    is_small_talk,
    needs_current_announcement_search,
)


class FakeSearchClient:
    """Small DDGS stand-in so search formatting can be tested offline."""

    def __init__(self, timeout=5):
        self.timeout = timeout
        self.calls = []

    def text(self, query, max_results):
        self.calls.append(("web", query, max_results))
        return [{"title": "Clearance guide", "url": "https://lasu.edu.ng/clearance", "body": "Bring your documents."}]

    def news(self, query, timelimit, max_results):
        self.calls.append(("news", query, timelimit, max_results))
        return [{"title": "Admission notice", "url": "https://lasu.edu.ng/news", "date": "2026-10-20", "body": "Screening update."}]


class MainHelperTests(unittest.TestCase):
    def test_prompt_describes_knowledge_base_and_web_search_fallback(self):
        self.assertIn("search the knowledge base first", SYSTEM_PROMPT)
        self.assertIn("use web_search", SYSTEM_PROMPT)
        self.assertIn("State the announcement date", SYSTEM_PROMPT)
        self.assertIn("Never invent facts, procedures, fees, dates", SYSTEM_PROMPT)

    def test_format_docs_preserves_filename_metadata(self):
        class Document:
            page_content = "Bring the required clearance documents."
            metadata = {"source": "knowledge_base/clearance.md", "page": 2}

        formatted = format_docs([Document()])

        self.assertIn("knowledge_base/clearance.md", formatted)
        self.assertIn("'page': 2", formatted)
        self.assertIn("Bring the required clearance documents.", formatted)

    def test_time_sensitive_question_detection(self):
        self.assertTrue(needs_current_announcement_search("Is the admission portal still open?"))
        self.assertTrue(needs_current_announcement_search("When is resumption?"))
        self.assertFalse(needs_current_announcement_search("How do I register my courses?"))

    def test_small_talk_check_is_exact_and_does_not_skip_real_questions(self):
        for message in ("hi", "Hello!", "thanks", "Good morning."):
            with self.subTest(message=message):
                self.assertTrue(is_small_talk(message))

        for message in (
            "hi, how do I register my courses?",
            "Is registration open?",
            "hi?",
            "thanks, when is resumption?",
        ):
            with self.subTest(message=message):
                self.assertFalse(is_small_talk(message))

    def test_format_web_results_handles_empty_results(self):
        self.assertEqual(
            format_web_results([]),
            "No relevant web results were found.",
        )

    def test_format_web_results_puts_official_lasu_sources_first(self):
        formatted = format_web_results(
            [
                {"title": "Other source", "url": "https://example.com/info", "body": "Other details."},
                {"title": "LASU Notice", "url": "https://www.lasu.edu.ng/news", "date": "2026-10-20", "body": "Official update."},
            ]
        )

        self.assertLess(formatted.index("LASU Notice"), formatted.index("Other source"))
        self.assertIn("Source: official LASU source", formatted)
        self.assertIn("Date: 2026-10-20", formatted)
        self.assertIn("URL: https://www.lasu.edu.ng/news", formatted)

    def test_search_adapter_uses_text_search_and_formats_results(self):
        clients = []

        def client_factory(timeout):
            client = FakeSearchClient(timeout=timeout)
            clients.append(client)
            return client

        result = _search_and_format("LASU clearance", "web", client_factory)

        self.assertEqual(clients[0].timeout, 5)
        self.assertEqual(clients[0].calls, [("web", "LASU clearance", 5)])
        self.assertIn("Clearance guide", result)

    def test_search_adapter_uses_month_window_for_news(self):
        clients = []

        def client_factory(timeout):
            client = FakeSearchClient(timeout=timeout)
            clients.append(client)
            return client

        result = _search_and_format("LASU admission announcement", "news", client_factory)

        self.assertEqual(
            clients[0].calls,
            [("news", "LASU admission announcement", "m", 5)],
        )
        self.assertIn("Admission notice", result)
        self.assertIn("2026-10-20", result)

    def test_injected_search_client_failure_returns_friendly_unavailable_result(self):
        def failing_client_factory(timeout):
            raise RuntimeError("offline test failure")

        result = _run_web_search_with_deadline(
            "LASU fees",
            "web",
            failing_client_factory,
            time.monotonic() + 30,
        )

        self.assertEqual(result, "Web search is unavailable right now.")

    def test_clean_text_converts_string_and_list_outputs(self):
        self.assertEqual(clean_text("A direct answer."), "A direct answer.")
        self.assertEqual(
            clean_text(["First part", {"text": " and second part."}]),
            "First part and second part.",
        )


if __name__ == "__main__":
    unittest.main()
