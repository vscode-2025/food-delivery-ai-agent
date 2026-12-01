import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import offline_demo


class OfflineDemoTests(unittest.TestCase):
    def test_credentials_are_unique_private_and_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "credentials.json"
            with patch.object(offline_demo, "CREDENTIALS_FILE", path):
                offline_demo.create_credentials()
                credentials = offline_demo.load_credentials()
                self.assertEqual(len(credentials), 10)
                self.assertEqual(len(set(credentials.values())), 10)
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                self.assertIsNotNone(offline_demo.authenticate("demo01", credentials["demo01"], credentials))
                self.assertIsNone(offline_demo.authenticate("demo01", credentials["demo02"], credentials))
                with self.assertRaises(FileExistsError):
                    offline_demo.create_credentials()

    def test_scripted_order_followup_and_ownership(self):
        order = offline_demo.get_orders_by_customer("demo01")[0]
        foreign = offline_demo.get_orders_by_customer("demo02")[0]
        response, pending = offline_demo.process_message("Where is my order?", "demo01")
        self.assertTrue(any(order["order_id"] in label for label, _ in response["choices"]))
        self.assertEqual(pending, "track")
        response, pending = offline_demo.process_message(order["order_id"], "demo01", pending)
        self.assertIn("In Progress", response["response"])
        self.assertIn("not live tracking", response["response"])
        self.assertEqual(pending, "offer_driver:210011")
        response, _ = offline_demo.process_message(f"Show details for {foreign['order_id']}", "demo01")
        self.assertIn("unavailable", response["response"])
        response, _ = offline_demo.process_message(f"Cancel order {order['order_id']}", "demo01")
        self.assertIn("No order", response["response"])
        response, _ = offline_demo.process_message("unrelated question", "demo01")
        self.assertEqual(response["intent"], "clarification_needed")

    def test_forty_distinct_cases_and_account_isolation(self):
        cases = [case for name in offline_demo.USERNAMES for case in offline_demo.get_cases(name)]
        for category in ("Missing order", "Food issue and refund", "Track order and contact driver", "Track ticket and contact agent"):
            matches = [case for case in cases if case["category"] == category]
            self.assertEqual(len(matches), 10)
            self.assertEqual(len({case["description"] for case in matches}), 10)
            self.assertEqual(len({case["order_id"] for case in matches}), 10)
        ticket = offline_demo.get_tickets_by_customer("demo02")[0]
        result, _ = offline_demo.process_message(f"Track ticket {ticket['ticket_id']}", "demo01")
        self.assertIn("couldn't find", result["response"])

    def test_all_case_responses_and_simulated_contacts(self):
        for username in offline_demo.USERNAMES:
            missing, refund, tracking, ticket = offline_demo.get_cases(username)
            messages = [
                (f"My order {missing['order_id']} never arrived", missing["description"], "no report"),
                (f"Request a refund for order {refund['order_id']}", refund["description"], "no refund"),
                (f"Track order {tracking['order_id']}", tracking["description"], "not live"),
                (f"Contact driver for order {tracking['order_id']}", "Simulated", "No message"),
                (f"Track ticket {ticket['ticket_id']}", ticket["description"], "not a real"),
                (f"Contact agent for ticket {ticket['ticket_id']}", "Simulated", "No real agent"),
            ]
            for prompt, first, second in messages:
                with self.subTest(username=username, prompt=prompt):
                    result, _ = offline_demo.process_message(prompt, username)
                    self.assertIn(first.lower(), result["response"].lower())
                    self.assertIn(second.lower(), result["response"].lower())
            expected_status = offline_demo.get_tickets_by_customer(username)[0]["status"]
            result, _ = offline_demo.process_message(f"Track ticket {ticket['ticket_id']}", username)
            self.assertIn(expected_status, result["response"])
        response, pending = offline_demo.process_message("Contact a real agent", "demo01")
        self.assertEqual(pending, "agent")
        result, pending = offline_demo.process_message("UE-300001", "demo01", pending)
        self.assertIn("No real agent", result["response"])
        self.assertIsNone(pending)

    def test_natural_phrases_and_interrupted_followup(self):
        greeting, pending = offline_demo.process_message("hello!", "demo01")
        self.assertEqual(greeting["intent"], "greeting")
        self.assertIsNone(pending)
        prompt, pending = offline_demo.process_message("I didn't receive my food", "demo01")
        self.assertEqual(pending, "missing")
        self.assertEqual(len(prompt["choices"]), 4)
        _, pending = offline_demo.process_message("could you help me?", "demo01", pending)
        self.assertEqual(pending, "missing")
        result, pending = offline_demo.process_message("210013", "demo01", pending)
        self.assertEqual(result["intent"], "report_delivery_problem")
        self.assertIsNone(pending)
        result, _ = offline_demo.process_message("My food was cold for 210012", "demo01")
        self.assertEqual(result["intent"], "check_refund_status")
        result, _ = offline_demo.process_message("thank you", "demo01")
        self.assertEqual(result["intent"], "greeting")
        _, pending = offline_demo.process_message("Track order 210011", "demo01")
        result, pending = offline_demo.process_message("yes please", "demo01", pending)
        self.assertIn("No message was sent", result["response"])
        self.assertIsNone(pending)
        _, pending = offline_demo.process_message("Track ticket UE-300001", "demo01")
        result, pending = offline_demo.process_message("yes", "demo01", pending)
        self.assertIn("No real agent", result["response"])
        self.assertIsNone(pending)
        result, pending = offline_demo.process_message("yes", "demo01", "offer_agent:UE-300002")
        self.assertIn("couldn't find", result["response"])
        self.assertEqual(pending, "agent")
        _, pending = offline_demo.process_message("Track order 210011", "demo01")
        result, pending = offline_demo.process_message("no thanks", "demo01", pending)
        self.assertEqual(result["intent"], "greeting")
        self.assertIsNone(pending)

    def test_offline_ui_login_and_chat_do_not_call_network(self):
        credentials = {name: f"test-pass-{name}" for name in offline_demo.USERNAMES}
        config = types.ModuleType("config")
        config.DEMO_MODE = True
        config.OFFLINE_DEMO = True
        config.DEMO_PASSWORD = ""
        for name in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "EMBEDDING_BASE_URL", "EMBEDDING_API_KEY", "EMBEDDING_MODEL"):
            setattr(config, name, "")
        config.validate_api_url = lambda *_: None
        with patch.dict("sys.modules", {"config": config}), \
             patch.object(offline_demo, "load_credentials", return_value=credentials), \
             patch("requests.post", side_effect=AssertionError("network call in offline mode")):
            app = AppTest.from_file(os.path.join(os.path.dirname(__file__), "app.py")).run()
            app.text_input[0].set_value("demo01")
            app.text_input[1].set_value(credentials["demo01"])
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertTrue(app.session_state["logged_in"])
            next(button for button in app.button if "Track an order" in button.label).click().run()
            self.assertEqual(app.session_state["pending_topic"], "track")
            app.button(key="reply_1_0").click().run()
            self.assertIn("not live tracking", app.session_state["messages"][-1]["content"])
            app.button(key="reply_3_0").click().run()
            self.assertIn("No message was sent", app.session_state["messages"][-1]["content"])
            app.radio[0].set_value("orders").run()
            self.assertFalse(app.exception)
            self.assertTrue(any("210011" in item.value for item in app.markdown))
            app.radio[0].set_value("cases").run()
            self.assertEqual(len(app.subheader), 4)
            next(button for button in app.button if button.label == "Track demo ticket").click().run()
            self.assertIn("UE-300001", app.session_state["messages"][-1]["content"])
            self.assertIn("Open", app.session_state["messages"][-1]["content"])
            app.radio[0].set_value("cases").run()
            next(button for button in app.button if button.label == "Simulate agent contact").click().run()
            self.assertIn("No real agent", app.session_state["messages"][-1]["content"])
            app.radio[0].set_value("tickets").run()
            self.assertTrue(any("UE-300001" in item.label for item in app.expander))
            self.assertTrue(any(button.label == "Simulate agent contact" for button in app.button))


if __name__ == "__main__":
    unittest.main()
