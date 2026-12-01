import os
import sys
import types
import unittest
from unittest.mock import Mock, patch

import streamlit as st
from requests import Response
from requests.exceptions import HTTPError
from streamlit.testing.v1 import AppTest


USER = {
    "user_id": "user_demo", "full_name": "Demo User", "email": "demo@example.com",
    "phone": "555", "default_address": "Demo address", "uber_one": False,
    "payment_methods": [],
}
ORDERS = [
    {
        "order_id": "100001", "restaurant": "Pizza Place", "items": ["Pizza"],
        "total": "12.00", "status": "In Progress", "order_time": "2026-04-02 12:00",
        "delivery_time": None, "address": "Demo address", "driver": "Pending",
        "payment_method": "Demo card", "rating": None, "special_instructions": None,
        "refund_status": None,
    },
    {
        "order_id": "100002", "restaurant": "Noodle Shop", "items": ["Noodles"],
        "total": "15.00", "status": "Delivered", "order_time": "2026-04-01 12:00",
        "delivery_time": "2026-04-01 12:30", "address": "Demo address", "driver": "Demo",
        "payment_method": "Demo card", "rating": "5", "special_instructions": None,
        "refund_status": None,
    },
]


def module(**attributes):
    result = types.ModuleType("test_stub")
    result.__dict__.update(attributes)
    return result


class SupportUiTests(unittest.TestCase):
    def setUp(self):
        self.process = Mock(return_value={
            "response": "Demo response", "intent": "view_order_details", "sources": [],
        })
        self.vectorstore = Mock()
        modules = {
            "agent": module(process_message=self.process),
            "memory": module(create_session=Mock(return_value="new-session")),
            "vectorstore": module(build_vectorstore=self.vectorstore),
            "users_db": module(authenticate=Mock(return_value=USER)),
            "orders_db": module(get_orders_by_customer=Mock(return_value=ORDERS)),
            "tickets_db": module(get_tickets_by_customer=Mock(return_value=[])),
            "config": module(
                DEMO_MODE=True, OFFLINE_DEMO=False, DEMO_PASSWORD="demo", LLM_BASE_URL="https://example.test",
                LLM_API_KEY="key", LLM_MODEL="model", EMBEDDING_BASE_URL="https://example.test",
                EMBEDDING_API_KEY="key", EMBEDDING_MODEL="model", validate_api_url=Mock(),
            ),
        }
        self.modules = patch.dict(sys.modules, modules)
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.app = AppTest.from_file(os.path.join(os.path.dirname(__file__), "app.py"))
        self.app.session_state["logged_in"] = True
        self.app.session_state["user"] = USER
        self.app.session_state["session_id"] = "session"
        self.app.session_state["messages"] = []
        self.app.run()
        self.assertFalse(self.app.exception)

    def test_quick_action_is_sent_once_and_new_chat_clears_history(self):
        next(button for button in self.app.button if "Track an order" in button.label).click().run()
        self.assertFalse(self.app.exception)
        self.process.assert_called_once_with("session", "Where is my order?", customer_id="user_demo")
        self.assertEqual(len(self.app.session_state["messages"]), 2)
        self.app.run()
        self.assertEqual(self.process.call_count, 1)
        next(button for button in self.app.button if "New Chat" in button.label).click().run()
        self.assertEqual(self.app.session_state["messages"], [])
        self.assertEqual(self.app.session_state["session_id"], "new-session")

    def test_order_filter_and_order_specific_chat(self):
        self.app.radio[0].set_value("orders").run()
        self.assertFalse(self.app.exception)
        self.app.selectbox[0].select("Delivered").run()
        self.assertEqual([button.key for button in self.app.button if button.key and button.key.startswith("order_help_")],
                         ["order_help_100002"])
        self.app.selectbox[0].select("All").run()
        self.app.text_input[0].set_value("not found").run()
        self.assertTrue(any("No orders match" in item.value for item in self.app.info))
        self.app.text_input[0].set_value("noodle").run()
        self.assertEqual([button.key for button in self.app.button if button.key and button.key.startswith("order_help_")],
                         ["order_help_100002"])
        self.app.button(key="order_help_100002").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.session_state["page"], "chat")
        self.process.assert_called_once_with(
            "session", "Show me the details for order 100002", customer_id="user_demo",
        )
        self.app.run()
        self.assertEqual(self.process.call_count, 1)

    def test_typed_chat_and_sign_out(self):
        self.app.chat_input[0].set_value("Hello").run()
        self.process.assert_called_once_with("session", "Hello", customer_id="user_demo")
        next(button for button in self.app.button if "Sign Out" in button.label).click().run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.session_state["logged_in"])
        self.assertEqual(self.app.session_state["messages"], [])
        self.assertEqual(self.app.session_state["page"], "chat")

    def test_embedding_quota_and_rate_limit_errors_are_actionable(self):
        for content, expected in (
            (b'{"error":{"code":"credit_balance_exhausted","type":"insufficient_quota"}}', "credit is exhausted"),
            (b'{"error":{"code":"rate_limit_exceeded"}}', "rate limiting"),
            (b"not json", "rate limiting"),
        ):
            with self.subTest(content=content):
                response = Response()
                response.status_code = 429
                response._content = content
                self.vectorstore.side_effect = HTTPError(response=response)
                st.cache_resource.clear()
                self.app.run()
                self.assertFalse(self.app.exception)
                self.assertTrue(any(expected in error.value for error in self.app.error))

    def test_other_embedding_http_errors_are_not_hidden(self):
        response = Response()
        response.status_code = 500
        self.vectorstore.side_effect = HTTPError(response=response)
        st.cache_resource.clear()
        self.app.run()
        self.assertTrue(self.app.exception)


if __name__ == "__main__":
    unittest.main()
