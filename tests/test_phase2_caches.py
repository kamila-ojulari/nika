import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import main


class PhaseTwoCacheTests(unittest.TestCase):
    def setUp(self):
        main.clear_answer_cache()

    def tearDown(self):
        main.clear_answer_cache()

    def test_answer_cache_uses_trimmed_lowercase_question_and_expires(self):
        main.cache_answer("  How do I register?  ", "Registration answer", now=100)

        self.assertEqual(
            main.get_cached_answer("how do i register?", now=101),
            "Registration answer",
        )
        self.assertIsNone(main.get_cached_answer("how do i register?", now=1900))

    def test_cache_is_bounded_to_maximum_entry_count(self):
        for index in range(main.ANSWER_CACHE_MAX_ENTRIES + 1):
            main.cache_answer(f"question {index}", f"answer {index}", now=100)

        self.assertEqual(len(main.answer_cache), main.ANSWER_CACHE_MAX_ENTRIES)
        self.assertIsNone(main.get_cached_answer("question 0", now=101))

    def test_news_refresh_updates_cache_from_background_search_results(self):
        app = SimpleNamespace(state=SimpleNamespace(cached_news_text="old news"))
        calls = []

        def fake_search(query, search_type):
            calls.append((query, search_type))
            return f"News result for {query}"

        refreshed = main.refresh_lasu_news_cache(app, search_function=fake_search)

        self.assertTrue(refreshed)
        self.assertEqual(len(calls), len(main.NEWS_REFRESH_QUERIES))
        self.assertTrue(all(search_type == "news" for _, search_type in calls))
        self.assertIn("News result for", app.state.cached_news_text)
        self.assertIsNotNone(app.state.cached_news_updated_at)

    def test_failed_news_refresh_keeps_last_good_copy(self):
        previous_news = "previous successful news"
        app = SimpleNamespace(state=SimpleNamespace(cached_news_text=previous_news))

        refreshed = main.refresh_lasu_news_cache(
            app,
            search_function=lambda query, search_type: main.NEWS_SEARCH_UNAVAILABLE_TEXT,
        )

        self.assertFalse(refreshed)
        self.assertEqual(app.state.cached_news_text, previous_news)

    def test_time_sensitive_request_uses_saved_news_without_starting_search(self):
        class FakeRetriever:
            def invoke(self, question):
                return []

        class FakePrompt:
            def format_messages(self, **values):
                return values

        with (
            patch.object(main.app.state, "retriever", FakeRetriever(), create=True),
            patch.object(main.app.state, "chat_prompt", FakePrompt(), create=True),
            patch.object(
                main.app.state,
                "cached_news_text",
                "Cached LASU notice dated 2026-12-01.",
                create=True,
            ),
            patch.object(main, "timed_web_search", side_effect=AssertionError("request searched")) as search,
        ):
            _, prompt_values = main.prepare_chat_request(
                "Is admission currently open?",
                "conversation-id",
                "3 December 2026",
                time.monotonic() + 5,
                stored_history=[],
            )

        self.assertEqual(
            prompt_values["news_text"],
            "Cached LASU notice dated 2026-12-01.",
        )
        search.assert_not_called()

    def test_new_conversation_cache_hit_skips_retrieval_and_model(self):
        main.cache_answer("How much are fees?", "The cached fees answer.")
        with (
            patch.object(main, "load_recent_history", return_value=[]),
            patch.object(main, "prepare_chat_request") as prepare,
            patch.object(main, "generate_answer") as generate,
            patch.object(main, "save_successful_turn") as save_turn,
        ):
            answer = main.ask(
                " HOW MUCH ARE FEES? ",
                "conversation-id",
                "3 December 2026",
                time.monotonic() + 5,
            )

        self.assertEqual(answer, "The cached fees answer.")
        prepare.assert_not_called()
        generate.assert_not_called()
        save_turn.assert_called_once_with(
            "conversation-id",
            " HOW MUCH ARE FEES? ",
            "The cached fees answer.",
        )


if __name__ == "__main__":
    unittest.main()
