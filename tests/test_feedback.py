import os
import logging
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from pydantic import ValidationError
from sqlalchemy import create_engine, select
from sqlalchemy.pool import StaticPool

import database
import main


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.env_patch = patch.dict(os.environ, {"STATS_DATABASE_URL": ""})
        self.env_patch.start()
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        self.engine_patch = patch.object(database, "engine", self.engine)
        self.engine_patch.start()
        self.stats_engine_patch = patch.object(database, "stats_engine", self.engine)
        self.stats_engine_patch.start()
        database.initialize_database()

    def tearDown(self):
        self.stats_engine_patch.stop()
        self.engine_patch.stop()
        self.env_patch.stop()
        self.engine.dispose()

    def test_feedback_request_validates_rating_and_text_lengths(self):
        with self.assertRaises(ValidationError):
            main.FeedbackRequest(
                conversation_id="conversation",
                message_id="message",
                visitor_id="visitor",
                rating="neutral",
            )

        with self.assertRaises(ValidationError):
            main.FeedbackRequest(
                conversation_id="c" * 129,
                message_id="message",
                visitor_id="visitor",
                rating="up",
            )

        request = main.FeedbackRequest(
            conversation_id="conversation",
            message_id="message",
            visitor_id="visitor",
            rating="down",
            question="q" * 1000,
            answer="a" * 1000,
        )
        self.assertEqual(len(request.question), 1000)
        self.assertEqual(len(request.answer), 1000)

    def test_invalid_reason_is_rejected_before_saving(self):
        request = main.FeedbackRequest(
            conversation_id="conversation",
            message_id="message",
            visitor_id="visitor",
            rating="down",
            reason="Made up reason",
        )

        with patch.object(main, "save_feedback") as save:
            with self.assertRaises(main.HTTPException) as raised:
                main.submit_feedback(request)

        self.assertEqual(raised.exception.status_code, 422)
        save.assert_not_called()

    def test_feedback_endpoint_returns_429_when_vote_limit_is_reached(self):
        request = main.FeedbackRequest(
            conversation_id="conversation",
            message_id="message",
            visitor_id="visitor",
            rating="up",
        )
        with patch.object(main, "save_feedback", return_value="rate_limited"):
            with self.assertRaises(main.HTTPException) as raised:
                main.submit_feedback(request)
        self.assertEqual(raised.exception.status_code, 429)

    def test_down_vote_requires_question_and_answer(self):
        request = main.FeedbackRequest(
            conversation_id="conversation",
            message_id="message",
            visitor_id="visitor",
            rating="down",
            reason="Incorrect",
        )
        with patch.object(main, "save_feedback") as save:
            with self.assertRaises(main.HTTPException) as raised:
                main.submit_feedback(request)
        self.assertEqual(raised.exception.status_code, 422)
        save.assert_not_called()

    def test_saving_up_vote_discards_text_and_down_vote_keeps_feedback(self):
        result_up = database.save_feedback(
            visitor_id="visitor-up",
            conversation_id="conversation-up",
            message_id="message-up",
            rating="up",
            question="should not persist",
            answer="should not persist",
        )
        result_down = database.save_feedback(
            visitor_id="visitor-down",
            conversation_id="conversation-down",
            message_id="message-down",
            rating="down",
            reason="Incorrect",
            question="Question text",
            answer="Answer text",
        )

        with database.Session(self.engine) as session:
            rows = session.scalars(select(database.FeedbackRecord)).all()

        self.assertEqual((result_up, result_down), ("saved", "saved"))
        up_vote = next(row for row in rows if row.rating == "up")
        down_vote = next(row for row in rows if row.rating == "down")
        self.assertIsNone(up_vote.question)
        self.assertIsNone(up_vote.answer)
        self.assertEqual(down_vote.reason, "Incorrect")
        self.assertEqual(down_vote.question, "Question text")
        self.assertEqual(down_vote.answer, "Answer text")

    def test_duplicate_vote_is_ignored_and_rate_limit_returns_status(self):
        self.assertEqual(
            database.save_feedback("visitor", "conversation", "same-message", "up"),
            "saved",
        )
        self.assertEqual(
            database.save_feedback("visitor", "conversation", "same-message", "down"),
            "duplicate",
        )

        for index in range(30):
            self.assertEqual(
                database.save_feedback("limited", "conversation", f"message-{index}", "up"),
                "saved",
            )
        self.assertEqual(
            database.save_feedback("limited", "conversation", "message-30", "up"),
            "rate_limited",
        )

    def test_stats_include_lagos_daily_metrics_and_feedback_totals(self):
        now = datetime.now(timezone.utc)
        with database.Session(self.engine) as session, session.begin():
            session.add_all(
                [
                    database.UsageRecord(
                        timestamp=now - timedelta(days=40),
                        visitor_id="returning",
                        conversation_id="old-chat",
                        response_time_seconds=4.0,
                    ),
                    database.UsageRecord(
                        timestamp=now - timedelta(minutes=2),
                        visitor_id="returning",
                        conversation_id="today-chat-1",
                        response_time_seconds=2.0,
                    ),
                    database.UsageRecord(
                        timestamp=now - timedelta(minutes=1),
                        visitor_id="new-visitor",
                        conversation_id="today-chat-2",
                        response_time_seconds=3.0,
                    ),
                ]
            )

        database.save_feedback("returning", "today-chat-1", "message-up", "up")
        database.save_feedback(
            "new-visitor", "today-chat-2", "message-down", "down",
            reason="Incorrect", question="Question", answer="Answer",
        )
        stats = database.get_usage_stats()
        today = stats["daily"]["items"][-1]

        self.assertEqual(stats["questions"]["total"], 3)
        self.assertEqual(stats["unique_visitors"]["total"], 2)
        self.assertEqual(today["questions"], 2)
        self.assertEqual(today["active_visitors"], 2)
        self.assertEqual(today["new_visitors"], 1)
        self.assertEqual(stats["thumbs_up_total"], 1)
        self.assertEqual(stats["thumbs_down_total"], 1)

    def test_usage_storage_failure_is_logged_and_swallowed(self):
        request = main.ChatRequest(
            message="test question",
            conversation_id="conversation",
            visitor_id="visitor",
        )
        with patch.object(main, "record_usage", side_effect=RuntimeError("database unavailable")):
            with self.assertLogs(main.logger, level="WARNING") as captured:
                main.record_successful_usage(request, 1.25)

        self.assertIn("Usage record failed", captured.output[0])
        self.assertNotIn("test question", captured.output[0])

    def test_admin_endpoints_use_same_key_check(self):
        with patch.dict(os.environ, {"ADMIN_KEY": "test-admin-key"}):
            with patch.object(main, "get_usage_stats", return_value={"thumbs_up_total": 2}):
                self.assertEqual(main.admin_stats("test-admin-key"), {"thumbs_up_total": 2})

            with patch.object(main, "get_recent_negative_feedback", return_value=[]):
                self.assertEqual(main.admin_feedback("test-admin-key"), [])

            for endpoint in (main.admin_stats, main.admin_feedback):
                with self.assertRaises(main.HTTPException) as raised:
                    endpoint("wrong-key")
                self.assertEqual(raised.exception.status_code, 404)

        with patch.dict(os.environ, {"ADMIN_KEY": ""}):
            with self.assertRaises(main.HTTPException) as raised:
                main.admin_feedback("test-admin-key")
            self.assertEqual(raised.exception.status_code, 404)

    def test_access_log_filter_redacts_admin_query_key(self):
        record = logging.LogRecord(
            "uvicorn.access",
            logging.INFO,
            "test.py",
            1,
            '%s - "%s %s HTTP/%s" %d',
            ("127.0.0.1", "GET", "/admin/feedback?key=secret-value", "1.1", 200),
            None,
        )

        self.assertTrue(main.AdminKeyAccessLogFilter().filter(record))
        self.assertNotIn("secret-value", record.getMessage())
        self.assertIn("[redacted]", record.getMessage())


if __name__ == "__main__":
    unittest.main()
