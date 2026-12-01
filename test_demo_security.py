import importlib.util
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import actions
import agent
import config
import memory
import orders_db
import tickets_db
import users_db
import llm_client
import vectorstore


class ConfigurationTests(unittest.TestCase):
    def test_gitignore_protects_local_data_and_allows_example(self):
        with tempfile.TemporaryDirectory() as directory:
            shutil.copyfile(os.path.join(os.path.dirname(__file__), ".gitignore"), os.path.join(directory, ".gitignore"))
            subprocess.run(["git", "init", "-q", directory], check=True)
            names = [
                ".env", ".env.local", ".env.example", ".streamlit/secrets.toml",
                "nested/orders.db", "nested/orders.sqlite", "nested/orders.sqlite3",
                "data/chroma/cache", ".pytest_cache/cache", ".DS_Store",
            ]
            result = subprocess.run(
                ["git", "-C", directory, "check-ignore", "--no-index", "--stdin"],
                input="\n".join(names) + "\n", text=True, capture_output=True, check=True,
            )
            self.assertEqual(set(result.stdout.splitlines()), set(names) - {".env.example"})

    def test_dotenv_loading_precedence_and_disabled_default(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path = os.path.join(directory, "config.py")
            shutil.copyfile(config.__file__, config_path)
            env_path = os.path.join(directory, ".env")

            def load_config():
                spec = importlib.util.spec_from_file_location("isolated_config", config_path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                return module

            with patch.dict(os.environ, {}, clear=True):
                self.assertFalse(load_config().DEMO_MODE)
                with open(env_path, "w", encoding="utf-8") as file:
                    file.write("APP_MODE=demo\nLLM_API_KEY=file-value\nLLM_MODEL=\n")
                loaded = load_config()
                self.assertTrue(loaded.DEMO_MODE)
                self.assertEqual(loaded.LLM_API_KEY, "file-value")
                self.assertEqual(loaded.LLM_MODEL, "")

            with patch.dict(os.environ, {"APP_MODE": "disabled", "LLM_API_KEY": "env-value"}, clear=True):
                loaded = load_config()
                self.assertFalse(loaded.DEMO_MODE)
                self.assertEqual(loaded.LLM_API_KEY, "env-value")

    def test_api_url_validation(self):
        for value in ("https://api.example.test/v1", "http://localhost:8000", "http://127.0.0.1:8000", "http://[::1]:8000"):
            with self.subTest(value=value):
                config.validate_api_url(value, "API_URL")
        for value in ("", "http://api.example.test", "https://user:pass@example.test", "https://example.test?key=secret", "https://example.test/#fragment", "https://example.test:99999", "https://example.test:0"):
            with self.subTest(value=value), self.assertRaises((ValueError, RuntimeError)):
                config.validate_api_url(value, "API_URL")

    def test_missing_model_never_sends_request(self):
        with patch.object(llm_client, "LLM_BASE_URL", "https://example.invalid"), \
             patch.object(llm_client, "LLM_API_KEY", "example-key"), \
             patch.object(llm_client, "LLM_MODEL", ""), \
             patch.object(llm_client.requests, "post") as post:
            with self.assertRaisesRegex(RuntimeError, "LLM_MODEL"):
                llm_client.chat_completion([])
            post.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "EMBEDDING_MODEL"):
            vectorstore.RemoteEmbeddingFunction("https://example.invalid", "example-key", "")


class DemoSecurityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        for module, name, filename in (
            (memory, "MEMORY_DB", "memory.db"),
            (orders_db, "ORDERS_DB", "orders.db"),
            (tickets_db, "TICKETS_DB", "tickets.db"),
        ):
            p = patch.object(module, name, os.path.join(self.temp.name, filename))
            p.start()
            self.addCleanup(p.stop)
        p = patch.object(config, "DEMO_MODE", True)
        p.start()
        self.addCleanup(p.stop)
        self.session = memory.create_session("user_samir")

    def run_tool(self, name, params, customer="user_samir"):
        memory.set_state(self.session, f"tool_{name}_params", params)
        return actions.execute_tool(self.session, name, customer)

    def test_authentication_requires_enabled_mode_and_configured_password(self):
        with patch.object(users_db, "DEMO_PASSWORD", "configured-secret"):
            with patch.object(users_db, "DEMO_MODE", False):
                self.assertIsNone(users_db.authenticate("samir", "configured-secret"))
            with patch.object(users_db, "DEMO_MODE", True):
                self.assertIsNone(users_db.authenticate("samir", "wrong"))
                self.assertNotIn("password", users_db.authenticate("samir", "configured-secret"))
        with patch.object(users_db, "DEMO_MODE", True), patch.object(users_db, "DEMO_PASSWORD", ""):
            self.assertIsNone(users_db.authenticate("samir", ""))

    def test_disabled_demo_and_missing_keys_fail_closed(self):
        with patch.object(config, "DEMO_MODE", False):
            with self.assertRaises(RuntimeError):
                actions.execute_tool(self.session, "track_order", "user_samir")
        for name in ("LLM_API_KEY", "EMBEDDING_API_KEY"):
            with self.assertRaisesRegex(RuntimeError, name):
                config.require_configured("", name)
        with patch.object(llm_client, "LLM_BASE_URL", "https://example.invalid"), \
             patch.object(llm_client, "LLM_API_KEY", ""), \
             patch.object(llm_client.requests, "post") as post:
            with self.assertRaisesRegex(RuntimeError, "LLM_API_KEY"):
                llm_client.chat_completion([])
            post.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "EMBEDDING_API_KEY"):
            vectorstore.RemoteEmbeddingFunction("https://example.invalid", "", "model")

    def test_app_stops_before_vectorstore_when_disabled_or_public(self):
        class StopApp(Exception):
            pass

        for enabled, address in ((False, "127.0.0.1"), (True, "0.0.0.0")):
            with self.subTest(enabled=enabled, address=address):
                streamlit = MagicMock()
                streamlit.get_option.return_value = address
                streamlit.stop.side_effect = StopApp
                with patch.dict(sys.modules, {"streamlit": streamlit}), \
                     patch.object(config, "DEMO_MODE", enabled), \
                     patch.object(vectorstore, "build_vectorstore") as build:
                    with self.assertRaises(StopApp):
                        runpy.run_path(os.path.join(os.path.dirname(__file__), "app.py"))
                    build.assert_not_called()
                    streamlit.error.assert_called_once()

    def test_session_identity_must_match_before_memory_or_action(self):
        result = agent.process_message(self.session, "hello", "user_yuyan")
        self.assertEqual(result["intent"], "unauthorized")
        self.assertEqual(memory.get_history(self.session), [])
        self.assertIn("not authorized", self.run_tool("cancel_order", {
            "order_id": "100004", "confirm": "yes",
        }, "user_yuyan"))
        self.assertEqual(orders_db.get_order("100004")["status"], "In Progress")

    def test_other_customers_orders_and_tickets_are_unavailable(self):
        foreign = orders_db.get_orders_by_customer("user_yuyan")[0]
        ticket = tickets_db.create_ticket("user_yuyan", foreign["order_id"], "Test", {})
        for name, params in (
            ("track_order", {"order_id": foreign["order_id"]}),
            ("view_order_details", {"order_id": foreign["order_id"]}),
            ("check_refund_status", {"order_id": foreign["order_id"]}),
            ("contact_driver", {"order_id": foreign["order_id"], "message": "hello"}),
            ("cancel_order", {"order_id": foreign["order_id"], "confirm": "yes"}),
            ("report_missing_items", {"order_id": foreign["order_id"], "missing_items": "fries"}),
            ("report_wrong_items", {"order_id": foreign["order_id"], "wrong_items": "a", "expected_items": "b"}),
            ("report_delivery_problem", {"order_id": foreign["order_id"], "problem_type": "late"}),
            ("lookup_ticket", {"ticket_id": ticket["ticket_id"]}),
        ):
            with self.subTest(name=name):
                self.assertIn("unavailable", self.run_tool(name, params))
        self.assertEqual(orders_db.get_order(foreign["order_id"])["status"], foreign["status"])
        self.assertEqual(tickets_db.get_tickets_by_customer("user_samir"), [])

    def test_cancel_requires_separate_user_confirmation(self):
        with patch.object(actions, "_get_policy", return_value=""):
            response = agent._handle_tool_call(
                self.session, "cancel_order",
                {"order_id": "100004", "confirm": "yes"}, "cancel order 100004", "user_samir",
            )
            self.assertIn("sure", response.lower())
            self.assertIn("100004", response)
            self.assertEqual(orders_db.get_order("100004")["status"], "In Progress")
            response = agent._handle_followup(self.session, "yes", "user_samir")
            self.assertIn("Demo simulation", response)
            self.assertEqual(orders_db.get_order("100004")["status"], "Cancelled")

    def test_no_confirmation_and_order_id_followup_do_not_cancel(self):
        agent._handle_tool_call(self.session, "cancel_order", {}, "cancel order", "user_samir")
        response = agent._handle_followup(self.session, "100004", "user_samir")
        self.assertIn("sure", response.lower())
        self.assertEqual(orders_db.get_order("100004")["status"], "In Progress")
        agent._handle_followup(self.session, "no", "user_samir")
        self.assertEqual(orders_db.get_order("100004")["status"], "In Progress")

    def test_report_validation_and_duplicate_prevention(self):
        params = {"order_id": "100004", "missing_items": "fries"}
        self.assertIn("not eligible", self.run_tool("report_missing_items", params))
        self.assertEqual(orders_db.get_order("100004")["status"], "In Progress")
        params["order_id"] = "100001"
        result = self.run_tool("report_missing_items", params)
        self.assertIn("under review", result.lower())
        self.assertIn("already recorded", self.run_tool("report_missing_items", params))
        tickets = tickets_db.get_tickets_by_customer("user_samir")
        self.assertEqual(len(tickets), 1)
        self.assertEqual(tickets[0]["status"], "Under Review")

    def test_delivery_report_does_not_claim_a_refund_or_change_active_status(self):
        result = self.run_tool("report_delivery_problem", {
            "order_id": "100004", "problem_type": "not delivered",
        })
        self.assertIn("no refund eligibility", result.lower())
        self.assertEqual(orders_db.get_order("100004")["status"], "In Progress")
        self.assertIn("not eligible", self.run_tool("cancel_order", {
            "order_id": "100004", "confirm": "yes",
        }))

    def test_invalid_or_incomplete_arguments_fail_closed(self):
        self.assertIn("missing", self.run_tool("contact_support", {"issue_summary": "help"}))
        self.assertIn("Urgency", self.run_tool("contact_support", {
            "issue_summary": "help", "urgency": "urgent",
        }))
        self.assertEqual(tickets_db.get_tickets_by_customer("user_samir"), [])


if __name__ == "__main__":
    unittest.main()
