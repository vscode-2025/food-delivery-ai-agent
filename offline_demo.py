"""Local, read-only demonstration accounts and scripted support responses."""

import hmac
import json
import os
import re
import secrets
from pathlib import Path

from config import WRITABLE_DIR

CREDENTIALS_FILE = Path(WRITABLE_DIR) / "offline_credentials.json"
USERNAMES = tuple(f"demo{i:02d}" for i in range(1, 11))

MISSING_CASES = (
    "Marked delivered but not at the door", "Delivery is late and has not arrived",
    "Order left at the wrong entrance", "Driver could not find the address",
    "Delivery photo does not show the customer's door", "Order missing after a contactless delivery",
    "Order sent to an old address", "Order not received at the apartment lobby",
    "Delivery marked complete before arrival", "Customer cannot locate a pickup order",
)
FOOD_CASES = (
    "Food arrived cold", "Food arrived spilled", "Food was undercooked",
    "Incorrect meal delivered", "Food arrived damaged", "Missing main dish",
    "Food quality was poor", "Meal did not match dietary instructions",
    "Food arrived stale", "Drink spilled over the meal",
)
TRACKING_CASES = (
    "Driver is heading to the restaurant", "Restaurant is preparing the order",
    "Driver is waiting for pickup", "Driver has picked up the order",
    "Driver is on the way", "Driver is near the destination",
    "Delivery is delayed by traffic", "Driver is looking for the entrance",
    "Delivery is approaching the lobby", "Order is ready for delivery",
)
TICKET_CASES = (
    ("Open", "Missing order report received"),
    ("Under Review", "Cold food refund request"),
    ("Investigating", "Delivery to the wrong entrance"),
    ("Under Review", "Damaged meal report"),
    ("Open", "Incorrect meal report"),
    ("Investigating", "Delivery marked complete but missing"),
    ("Under Review", "Missing main dish report"),
    ("Open", "Late delivery complaint"),
    ("Investigating", "Spilled drink report"),
    ("Auto-Resolved", "Previous order inquiry"),
)


def create_credentials():
    credentials = {name: secrets.token_urlsafe(12) for name in USERNAMES}
    CREDENTIALS_FILE.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(CREDENTIALS_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as file:
        json.dump(credentials, file, indent=2)
        file.write("\n")


def load_credentials():
    with CREDENTIALS_FILE.open(encoding="utf-8") as file:
        credentials = json.load(file)
    if (
        not isinstance(credentials, dict)
        or set(credentials) != set(USERNAMES)
        or any(not isinstance(value, str) or not value.strip() for value in credentials.values())
        or len(set(credentials.values())) != len(USERNAMES)
    ):
        raise ValueError("Offline credentials must contain ten distinct, nonempty passcodes for demo01 through demo10.")
    return credentials


def authenticate(username, password, credentials):
    username = username.strip().lower()
    expected = credentials.get(username)
    if expected is None or not hmac.compare_digest(password.encode("utf-8"), expected.encode("utf-8")):
        return None
    number = int(username[-2:])
    return {
        "user_id": username, "username": username, "full_name": f"Demo User {number:02d}",
        "email": f"{username}@example.com", "phone": "Demo only",
        "default_address": "123 Demo Street", "uber_one": number % 2 == 0,
        "payment_methods": ["Demo card"],
    }


def get_orders_by_customer(customer_id):
    if customer_id not in USERNAMES:
        return []
    number = int(customer_id[-2:])
    common = {
        "address": "123 Demo Street", "payment_method": "Demo card",
        "special_instructions": None,
    }
    return [
        {
            **common, "order_id": str(210000 + number * 10 + 1),
            "restaurant": "Demo Pizza Kitchen", "items": ["Pizza", "Garlic bread"],
            "total": "24.50", "status": "In Progress", "order_time": "2026-04-06 11:30",
            "delivery_time": None, "driver": "Demo driver", "rating": None,
            "refund_status": None, "scenario": TRACKING_CASES[number - 1],
        },
        {
            **common, "order_id": str(210000 + number * 10 + 2),
            "restaurant": "Demo Noodle House", "items": ["Noodles", "Iced tea"],
            "total": "19.75", "status": "Delivered", "order_time": "2026-04-05 18:00",
            "delivery_time": "2026-04-05 18:42", "driver": "Demo driver", "rating": "5",
            "refund_status": "Awaiting simulated refund review.",
            "scenario": FOOD_CASES[number - 1],
        },
        {
            **common, "order_id": str(210000 + number * 10 + 3),
            "restaurant": "Demo Garden Kitchen", "items": ["Rice bowl", "Juice"],
            "total": "22.00", "status": "Delivery Issue", "order_time": "2026-04-04 18:00",
            "delivery_time": None, "driver": "Demo driver", "rating": None,
            "refund_status": None, "scenario": MISSING_CASES[number - 1],
        },
        {
            **common, "order_id": str(210000 + number * 10 + 4),
            "restaurant": "Demo Cafe", "items": ["Sandwich", "Tea"],
            "total": "16.50", "status": "Delivered", "order_time": "2026-04-03 12:00",
            "delivery_time": "2026-04-03 12:40", "driver": "Demo driver", "rating": None,
            "refund_status": None, "scenario": TICKET_CASES[number - 1][1],
        },
    ]


def get_tickets_by_customer(customer_id):
    if customer_id not in USERNAMES:
        return []
    number = int(customer_id[-2:])
    status, description = TICKET_CASES[number - 1]
    return [{
        "ticket_id": f"UE-{300000 + number}", "customer_id": customer_id,
        "order_id": str(210000 + number * 10 + 4), "ticket_type": description,
        "status": status, "details": {}, "resolution": None, "created_at": 1775222400,
    }]


def get_cases(customer_id):
    orders = get_orders_by_customer(customer_id)
    if not orders:
        return []
    ticket = get_tickets_by_customer(customer_id)[0]
    return [
        {"category": "Missing order", "description": orders[2]["scenario"],
         "order_id": orders[2]["order_id"], "ticket_id": None},
        {"category": "Food issue and refund", "description": orders[1]["scenario"],
         "order_id": orders[1]["order_id"], "ticket_id": None},
        {"category": "Track order and contact driver", "description": orders[0]["scenario"],
         "order_id": orders[0]["order_id"], "ticket_id": None},
        {"category": "Track ticket and contact agent", "description": ticket["ticket_type"],
         "order_id": ticket["order_id"], "ticket_id": ticket["ticket_id"]},
    ]


def process_message(message, customer_id, pending_topic=None):
    text = message.lower().strip()
    ticket_id = re.search(r"\bue-\d{6}\b", text, re.IGNORECASE)
    order_id = re.search(r"(?<![\w-])\d{5,7}\b", text)
    if pending_topic and pending_topic.startswith(("offer_agent:", "offer_driver:")):
        if re.fullmatch(r"(yes|yeah|yep|sure|please|yes please)[!. ]*", text):
            offer, item_id = pending_topic.split(":", 1)
            prompt = (f"Contact agent for ticket {item_id}" if offer == "offer_agent"
                      else f"Contact driver for order {item_id}")
            return process_message(prompt, customer_id)
        if re.fullmatch(r"(no|no thanks|no thank you|not now)[!. ]*", text):
            return _result("Of course. Is there anything else I can help you explore?", "greeting"), None
    if re.fullmatch(r"(hi|hello|hey|good (morning|afternoon|evening))[!. ]*", text):
        return _result(
            "Hi! I'm here to help you explore your demo orders. What can I help with today?",
            "greeting",
        ), pending_topic
    if re.fullmatch(r"(thanks|thank you|thank you so much)[!. ]*", text):
        return _result("You're welcome! Is there anything else I can help you explore?", "greeting"), pending_topic
    if "cancel" in text:
        return _result("This is a read-only demo. No order was cancelled.", "out_of_scope"), None
    if "agent" in text or "representative" in text or "real person" in text:
        topic = "agent"
    elif "ticket" in text:
        topic = "ticket"
    elif ticket_id and pending_topic in ("ticket", "agent"):
        topic = pending_topic
    elif "driver" in text or "delivery man" in text:
        topic = "driver"
    elif "refund" in text or any(word in text for word in ("cold", "undercooked", "spilled", "spoiled", "wrong food", "wrong meal")):
        topic = "refund"
    elif any(phrase in text for phrase in (
        "missing", "never arrived", "not arrived", "didn't arrive", "did not arrive",
        "hasn't arrived", "has not arrived", "wasn't delivered", "was not delivered",
        "didn't receive", "did not receive", "never received",
    )):
        topic = "missing"
    elif "track" in text or "where" in text or "delivery" in text:
        topic = "track"
    elif "detail" in text:
        topic = "details"
    elif order_id and pending_topic in ("track", "refund", "missing", "details", "driver"):
        topic = pending_topic
    elif ticket_id:
        topic = "ticket"
    elif order_id:
        orders = get_orders_by_customer(customer_id)
        order = next((item for item in orders if item["order_id"] == order_id.group()), None)
        if order is None:
            return _result("I couldn't find that order in this demo account. Please check the ID and try again.", "clarification_needed"), None
        return _result(
            f"I found order **#{order['order_id']}** from {order['restaurant']}. What would you like to do?",
            "clarification_needed",
            [
                ("Track order", f"Track order {order['order_id']}"),
                ("View details", f"Show details for order {order['order_id']}"),
                ("Food or refund issue", f"Check refund for order {order['order_id']}"),
            ],
        ), None
    else:
        return _result(
            "I'm not quite sure what you need. Try a topic above, or tell me if an order is missing, your food had a problem, or you'd like to check a ticket.",
            "clarification_needed",
        ), pending_topic

    if topic in ("ticket", "agent"):
        tickets = get_tickets_by_customer(customer_id)
        if not ticket_id:
            choices = [(f"{ticket['ticket_id']} · {ticket['status']}", ticket["ticket_id"]) for ticket in tickets]
            return _result(
                "Of course. Which demo ticket would you like help with? Select it below or type its ID.",
                "clarification_needed", choices,
            ), topic
        ticket = next((item for item in tickets if item["ticket_id"] == ticket_id.group().upper()), None)
        if ticket is None:
            return _result("I couldn't find that ticket in this demo account. Please check the ID and try again.", "clarification_needed"), topic
        if topic == "agent":
            return _result(
                f"I can show you what an agent handoff would look like for **{ticket['ticket_id']}**.\n\n"
                "This is simulated: No real agent was contacted and no request was sent.",
                "contact_support",
            ), None
        return _result(
            f"I found your demo ticket **{ticket['ticket_id']}**.\n\n"
            f"**Status:** {ticket['status']}  \n**About:** {ticket['ticket_type']}\n\n"
            "Would you like to see an agent handoff? This is not a real support ticket.",
            "lookup_ticket",
            [("Simulate agent contact", f"Contact agent for ticket {ticket['ticket_id']}")],
        ), f"offer_agent:{ticket['ticket_id']}"

    orders = get_orders_by_customer(customer_id)
    if not order_id:
        choices = [
            (f"{order['restaurant']} · #{order['order_id']}", order["order_id"])
            for order in orders
        ]
        return _result(
            "I can help with that. Which demo order do you mean? Select one below or type its order ID.",
            "clarification_needed", choices,
        ), topic
    order = next((item for item in orders if item["order_id"] == order_id.group()), None)
    if order is None:
        return _result("That order is unavailable for this demo account. Check the order ID.", "clarification_needed"), topic
    if topic == "refund":
        answer = order["refund_status"] or "No refund recorded in this demo."
        return _result(
            f"I'm sorry there was a problem with your food. Here's the demo information for **#{order['order_id']}**:\n\n"
            f"**Issue:** {order['scenario']}  \n**Refund status:** {answer}\n\n"
            "This is a simulation; no refund was requested or issued.", "check_refund_status",
            [("Check my ticket", "Look up my support ticket")],
        ), None
    if topic == "missing":
        return _result(
            f"I'm sorry your order hasn't arrived. For demo order **#{order['order_id']}**, "
            f"the example says: {order['scenario']}.\n\n"
            "This is a scripted example; no report or ticket was created.", "report_delivery_problem",
            [("Check order status", f"Track order {order['order_id']}"),
             ("Check my ticket", "Look up my support ticket")],
        ), None
    if topic == "driver":
        return _result(
            f"Here's what contacting the driver for **#{order['order_id']}** would look like.\n\n"
            "Simulated contact only: No message was sent and no driver was contacted.", "contact_driver",
        ), None
    if topic == "track":
        return _result(
            f"Here's the latest demo update for **#{order['order_id']}** from {order['restaurant']}:\n\n"
            f"**Status:** {order['status']}  \n**Update:** {order['scenario']}\n\n"
            "This is not live tracking. Would you like to simulate contacting the driver?", "track_order",
            [("Simulate driver contact", f"Contact driver for order {order['order_id']}"),
             ("View order details", f"Show details for order {order['order_id']}")],
        ), f"offer_driver:{order['order_id']}"
    return _result(
        f"Here are the details for demo order **#{order['order_id']}**:\n\n"
        f"**Restaurant:** {order['restaurant']}  \n**Items:** {', '.join(order['items'])}  \n"
        f"**Total:** ${order['total']}  \n**Status:** {order['status']}.", "view_order_details",
        [("Track order", f"Track order {order['order_id']}")],
    ), None


def _result(response, intent, choices=None):
    return {"response": response, "intent": intent, "sources": [], "eval_score": None, "choices": choices or []}


if __name__ == "__main__":
    import sys

    if sys.argv[1:] != ["--create-credentials"]:
        raise SystemExit("Usage: python offline_demo.py --create-credentials")
    create_credentials()
    print(f"Created local demo credentials at {CREDENTIALS_FILE}")
