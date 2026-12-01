"""
Tool execution engine for a local Uber Eats support simulation.

Each tool operates on simulated local records:
  - Instant tools: look up data, return it
  - Action tools: create tickets, update orders, explain policy, direct to forms
  - Escalation: connect to human support

RAG provides policy context for customer-facing messages.
Code executes the actual action (ticket, refund, status update).
"""

from __future__ import annotations
import random
from config import require_demo_mode
from memory import get_state, set_state, session_belongs_to
from orders_db import get_order, update_order_status, update_order_refund
from tickets_db import create_ticket, get_ticket, get_tickets_by_order
from tools import TOOLS
from vectorstore import retrieve as rag_retrieve
from llm_client import chat_completion

HELP_URL = "https://help.uber.com/en/ubereats"


# ── Helpers ──────────────────────────────────────────────────────────

def _doc_text(d) -> str:
    return getattr(d, "page_content", str(d))

def _doc_title(d) -> str:
    return getattr(d, "metadata", {}).get("title", "Unknown")

def _get_policy(query: str, k: int = 3) -> str:
    docs = rag_retrieve(query, k=k)
    if not docs:
        return ""
    return "\n".join(f"[{_doc_title(d)}]: {_doc_text(d)}" for d in docs)

def _policy_message(action_done: str, policy: str, order: dict, issue: str) -> str:
    """LLM writes customer message referencing policy + confirming action taken."""
    if not policy:
        return action_done
    try:
        return chat_completion([{"role": "user", "content": (
            f"You are an Uber Eats support agent. Write a brief, empathetic message to the customer.\n\n"
            f"ACTION ALREADY TAKEN: {action_done}\n"
            f"RELEVANT POLICY: {policy[:800]}\n"
            f"ORDER: #{order['order_id']} from {order['restaurant']}, total {order['total']}\n"
            f"ISSUE: {issue}\n\n"
            f"Confirm what was done, reference the policy naturally, mention timelines. "
            f"Do NOT ask the customer to do anything else — the action is complete. "
            f"Keep it to 2-3 sentences. No JSON."
        )}], temperature=0.3, max_tokens=200)
    except Exception:
        return action_done


# ── Parameter collection ─────────────────────────────────────────────

def get_next_missing_param(session_id: str, tool_name: str) -> str | None:
    collected = get_state(session_id, f"tool_{tool_name}_params", {})
    for p in TOOLS[tool_name]["required_params"]:
        if p not in collected:
            return p
    return None

def get_param_prompt(session_id: str, tool_name: str) -> str:
    param = get_next_missing_param(session_id, tool_name)
    if not param:
        return ""
    prompt = TOOLS[tool_name]["param_prompts"][param]
    if param == "order_id":
        prompt += "\n\n*You can find your order ID in the Orders tab in the sidebar.*"
    elif tool_name == "cancel_order" and param == "confirm":
        collected = get_state(session_id, f"tool_{tool_name}_params", {})
        prompt = f"Cancel order #{collected['order_id']}?\n\n{prompt}"
    return prompt

def store_param(session_id: str, tool_name: str, param: str, value: str):
    collected = get_state(session_id, f"tool_{tool_name}_params", {})
    collected[param] = value
    set_state(session_id, f"tool_{tool_name}_params", collected)

def clear_tool(session_id: str, tool_name: str):
    set_state(session_id, f"tool_{tool_name}_params", {})
    set_state(session_id, "current_tool", None)


# ── Main executor ────────────────────────────────────────────────────

def execute_tool(session_id: str, tool_name: str, customer_id: str = "") -> str:
    require_demo_mode()
    if not session_belongs_to(session_id, customer_id):
        return "This session is not authorized for that customer."
    params = get_state(session_id, f"tool_{tool_name}_params", {})
    executors = {
        "track_order": _exec_track_order,
        "check_refund_status": _exec_check_refund,
        "view_order_details": _exec_view_order,
        "contact_driver": _exec_contact_driver,
        "lookup_ticket": _exec_lookup_ticket,
        "cancel_order": _exec_cancel_order,
        "report_missing_items": _exec_report_missing,
        "report_wrong_items": _exec_report_wrong,
        "report_delivery_problem": _exec_report_delivery,
        "contact_support": _exec_contact_support,
    }
    executor = executors.get(tool_name)
    if not executor:
        clear_tool(session_id, tool_name)
        return "Sorry, that action isn't available right now."
    required = TOOLS[tool_name]["required_params"]
    if any(not isinstance(params.get(p), str) or not params[p].strip() for p in required):
        clear_tool(session_id, tool_name)
        return "The action is missing required information. Please start again."

    if "order_id" in required:
        order = get_order(params["order_id"])
        if not order or order["customer_id"] != customer_id:
            clear_tool(session_id, tool_name)
            return "Order not found or unavailable for this account."
        if tool_name == "cancel_order":
            if order["status"] != "In Progress" or order["refund_status"]:
                clear_tool(session_id, tool_name)
                return "This order is not eligible for cancellation."
        if tool_name in ("report_missing_items", "report_wrong_items", "report_delivery_problem"):
            is_not_delivered = tool_name == "report_delivery_problem" and params["problem_type"].strip().lower() in ("not delivered", "never arrived")
            if not order["status"].startswith("Delivered") and not (is_not_delivered and order["status"] == "In Progress"):
                clear_tool(session_id, tool_name)
                return "This order is not eligible for that report."
            if order["refund_status"] or "Reported Issue" in order["status"]:
                clear_tool(session_id, tool_name)
                return "An issue or refund is already recorded for this order."
    if tool_name == "lookup_ticket":
        ticket = get_ticket(params["ticket_id"])
        if not ticket or ticket["customer_id"] != customer_id:
            clear_tool(session_id, tool_name)
            return "Ticket not found or unavailable for this account."
    if tool_name == "contact_support" and params["urgency"].strip().lower() not in ("low", "medium", "high"):
        clear_tool(session_id, tool_name)
        return "Urgency must be low, medium, or high. Please start again."
    result = executor(params, customer_id)
    clear_tool(session_id, tool_name)
    return "**Demo simulation — no real Uber Eats action was performed.**\n\n" + result


# ══════════════════════════════════════════════════════════════════════
# INSTANT TOOLS — data lookup, no ticket
# ══════════════════════════════════════════════════════════════════════

def _exec_track_order(params: dict, customer_id: str) -> str:
    order = get_order(params["order_id"])
    if not order:
        return f"Order `{params['order_id']}` not found. Please check the order ID and try again."
    status = order["status"]
    if "In Progress" in status:
        eta = random.randint(10, 30)
        return (
            f"**Order #{order['order_id']} — Live Tracking**\n\n"
            f"**Restaurant:** {order['restaurant']}\n"
            f"**Items:** {', '.join(order['items'])}\n\n"
            f"**Status:** Your order is being prepared and a driver is on the way.\n"
            f"**Driver:** {order['driver']}\n"
            f"**ETA:** ~{eta} minutes\n\n"
            f"You can message your driver by saying *\"send a message to my driver\"*."
        )
    elif "Delivered" in status:
        return (
            f"**Order #{order['order_id']} — Delivered**\n\n"
            f"**Restaurant:** {order['restaurant']}\n"
            f"**Delivered at:** {order['delivery_time']}\n"
            f"**Driver:** {order['driver']}\n\n"
            f"If something was wrong with this order, I can help you report it."
        )
    elif "Cancelled" in status:
        return (
            f"**Order #{order['order_id']} — Cancelled**\n\n"
            f"**Restaurant:** {order['restaurant']}\n"
            f"**Refund:** {order['refund_status'] or 'Processing'}"
        )
    return f"**Order #{order['order_id']}** — Status: {status}"


def _exec_check_refund(params: dict, customer_id: str) -> str:
    order = get_order(params["order_id"])
    if not order:
        return f"Order `{params['order_id']}` not found."
    tickets = get_tickets_by_order(params["order_id"])
    refund = order["refund_status"]

    if refund:
        policy = _get_policy("refund processing time how long")
        msg = _policy_message(f"Refund status: {refund}", policy, order, "Checking refund status")
        result = (
            f"**Refund Status — Order #{order['order_id']}**\n\n"
            f"**Restaurant:** {order['restaurant']}\n"
            f"**Order total:** {order['total']}\n"
            f"**Refund:** {refund}\n\n"
            f"{msg}"
        )
    else:
        result = (
            f"**Order #{order['order_id']}** ({order['restaurant']})\n\n"
            f"No refund has been requested for this order. "
            f"If something was wrong, I can help you report it and start the refund process."
        )
    if tickets:
        result += "\n\n**Related tickets:** " + ", ".join(f"`{t['ticket_id']}`" for t in tickets)
    return result


def _exec_view_order(params: dict, customer_id: str) -> str:
    order = get_order(params["order_id"])
    if not order:
        return f"Order `{params['order_id']}` not found."
    items_str = "\n".join(f"  - {item}" for item in order["items"])
    result = (
        f"**Order #{order['order_id']}**\n\n"
        f"**Restaurant:** {order['restaurant']}\n**Status:** {order['status']}\n"
        f"**Items:**\n{items_str}\n\n"
        f"**Total:** {order['total']}\n**Ordered:** {order['order_time']}\n"
        f"**Delivered:** {order['delivery_time'] or 'Pending'}\n"
        f"**Driver:** {order['driver']}\n**Payment:** {order['payment_method']}"
    )
    if order["special_instructions"]:
        result += f"\n**Notes:** {order['special_instructions']}"
    if order["refund_status"]:
        result += f"\n\n**Refund:** {order['refund_status']}"
    return result


def _exec_contact_driver(params: dict, customer_id: str) -> str:
    order = get_order(params["order_id"])
    if not order:
        return f"Order `{params['order_id']}` not found."
    if "In Progress" not in order["status"]:
        return (
            f"Order #{order['order_id']} is **{order['status']}** — the driver is no longer on this delivery.\n\n"
            f"If you had a problem with the delivery, I can help you report it."
        )
    return (
        f"**Simulated message to {order['driver']}**\n\n"
        f"**Your message:** \"{params['message']}\"\n\n"
        f"No message was sent and no driver was notified."
    )


def _exec_lookup_ticket(params: dict, customer_id: str) -> str:
    ticket = get_ticket(params["ticket_id"])
    if not ticket:
        return f"Ticket `{params['ticket_id']}` not found. Please check the ID (format: UE-XXXXXX)."
    from datetime import datetime
    created = datetime.fromtimestamp(ticket["created_at"]).strftime("%Y-%m-%d %H:%M")
    result = (
        f"**Ticket {ticket['ticket_id']}**\n\n"
        f"**Type:** {ticket['ticket_type']}\n**Status:** {ticket['status']}\n"
        f"**Order:** #{ticket['order_id']}\n**Created:** {created}\n"
    )
    if ticket["details"]:
        for k, v in ticket["details"].items():
            result += f"**{k.replace('_', ' ').title()}:** {v}\n"
    if ticket["resolution"]:
        result += f"\n**Resolution:** {ticket['resolution']}"
    else:
        status_msgs = {
            "Investigating": "Simulated investigation status.",
            "Under Review": "Simulated review status; no real review is underway.",
            "Escalated to Agent": "Simulated escalation; no specialist has been contacted.",
            "Auto-Resolved": "Simulated resolution status.",
        }
        result += f"\n{status_msgs.get(ticket['status'], '')}"
    return result


# ══════════════════════════════════════════════════════════════════════
# ACTION TOOLS — simulate tickets and order updates
# ══════════════════════════════════════════════════════════════════════

def _exec_cancel_order(params: dict, customer_id: str) -> str:
    """
    Real Uber Eats cancellation behavior:
    - Free if restaurant hasn't accepted yet
    - Partial refund (total minus delivery fee) if accepted but not picked up
    - Full charge if driver has picked up
    """
    order = get_order(params["order_id"])
    if not order:
        return f"Order `{params['order_id']}` not found."
    confirm = params.get("confirm", "").lower().strip()
    if confirm not in ("yes", "y", "confirm", "sure", "ok"):
        return "No problem, your order has **not** been cancelled."

    # Determine cancellation outcome based on order status (simulates real Uber logic)
    status = order["status"]
    if "Delivered" in status:
        return f"Order #{order['order_id']} has already been delivered and cannot be cancelled. If there was an issue, I can help you report it."
    elif "Cancelled" in status:
        return f"Order #{order['order_id']} is already cancelled."

    # Execute cancellation
    update_order_status(params["order_id"], "Cancelled")

    if "In Progress" in status:
        # Restaurant has accepted — partial refund per Uber policy
        update_order_refund(params["order_id"], f"Partial refund — {order['total']} minus delivery fee (restaurant already preparing)")
        resolution = f"Cancelled after restaurant accepted. Partial refund of {order['total']} minus delivery fee."
    else:
        update_order_refund(params["order_id"], f"Full refund — {order['total']}")
        resolution = f"Cancelled before restaurant accepted. Full refund of {order['total']}."

    ticket = create_ticket(
        customer_id=customer_id, order_id=params["order_id"],
        ticket_type="Order Cancellation", details={"previous_status": status},
        status="Auto-Resolved", resolution=resolution,
    )

    return (
        f"**Order #{order['order_id']} — Cancelled**\n\n"
        f"**Ticket:** `{ticket['ticket_id']}`\n\n"
        f"Simulated result: {resolution} No real refund was issued."
    )


def _exec_report_missing(params: dict, customer_id: str) -> str:
    """Create a simulated report for review, without issuing a refund."""
    order = get_order(params["order_id"])
    if not order:
        return f"Order `{params['order_id']}` not found."

    missing = params["missing_items"]

    # A report is not evidence that a refund is eligible.
    ticket = create_ticket(
        customer_id=customer_id, order_id=params["order_id"],
        ticket_type="Missing Items",
        details={"missing_items": missing, "order_items": ", ".join(order["items"])},
        status="Under Review",
        resolution="Missing items reported; eligibility has not been verified.",
    )
    update_order_status(params["order_id"], "Delivered — Reported Issue")
    update_order_refund(params["order_id"], "Under review — missing items reported")

    return (
        f"**Missing Items Report — Order #{order['order_id']}**\n\n"
        f"**Ticket:** `{ticket['ticket_id']}`\n"
        f"**Restaurant:** {order['restaurant']}\n"
        f"**Missing:** {missing}\n\n"
        f"Your simulated report is under review. No refund eligibility or payment has been verified.\n\n"
        f"**Ticket reference:** `{ticket['ticket_id']}`"
    )


def _exec_report_wrong(params: dict, customer_id: str) -> str:
    """
    Real Uber Eats wrong items behavior:
    - Must report within 48 hours
    - Photos requested as evidence
    - Under review (not auto-resolved — needs verification)
    - Full refund or redelivery possible
    """
    order = get_order(params["order_id"])
    if not order:
        return f"Order `{params['order_id']}` not found."

    wrong = params["wrong_items"]
    expected = params["expected_items"]

    ticket = create_ticket(
        customer_id=customer_id, order_id=params["order_id"],
        ticket_type="Wrong Items",
        details={"wrong_items": wrong, "expected_items": expected},
        status="Under Review",
        resolution="Pending review — photo evidence requested",
    )
    update_order_status(params["order_id"], "Delivered — Reported Issue")
    update_order_refund(params["order_id"], "Under review — wrong items reported")

    return (
        f"**Wrong Items Report — Order #{order['order_id']}**\n\n"
        f"**Ticket:** `{ticket['ticket_id']}`\n"
        f"**Restaurant:** {order['restaurant']}\n"
        f"**Received:** {wrong}\n"
        f"**Expected:** {expected}\n\n"
        f"The simulated report is marked for review. No real review or refund has been started.\n\n"
        f"**Ticket reference:** `{ticket['ticket_id']}`"
    )


def _exec_report_delivery(params: dict, customer_id: str) -> str:
    """Record a simulated report without assuming eligibility for compensation."""
    order = get_order(params["order_id"])
    if not order:
        return f"Order `{params['order_id']}` not found."

    ticket = create_ticket(
        customer_id=customer_id, order_id=params["order_id"],
        ticket_type="Delivery Problem",
        details={"problem": params["problem_type"], "driver": order["driver"]},
        status="Under Review", resolution="Delivery problem reported; eligibility has not been verified.",
    )
    if order["status"].startswith("Delivered"):
        update_order_status(params["order_id"], "Delivered — Reported Issue")
    update_order_refund(params["order_id"], "Under review — delivery problem reported")

    return (
        f"**Delivery Issue Report — Order #{order['order_id']}**\n\n"
        f"**Ticket:** `{ticket['ticket_id']}`\n"
        f"**Restaurant:** {order['restaurant']}\n"
        f"**Problem:** {params['problem_type'].title()}\n"
        f"**Status:** Under Review\n\n"
        f"No refund eligibility, investigation, or payment has been verified.\n\n"
        f"**Ticket reference:** `{ticket['ticket_id']}`"
    )


# ══════════════════════════════════════════════════════════════════════
# ESCALATION — connect to human support
# ══════════════════════════════════════════════════════════════════════

def _exec_contact_support(params: dict, customer_id: str) -> str:
    ticket = create_ticket(
        customer_id=customer_id, order_id="N/A",
        ticket_type="Support Escalation",
        details={"issue": params["issue_summary"], "urgency": params["urgency"]},
        status="Escalated to Agent",
    )
    return (
        f"**Simulated Support Request**\n\n"
        f"**Ticket:** `{ticket['ticket_id']}`\n"
        f"**Issue:** {params['issue_summary']}\n"
        f"**Priority:** {params['urgency'].capitalize()}\n\n"
        f"No support specialist has been contacted.\n\n"
        f"**Ticket reference:** `{ticket['ticket_id']}`"
    )
