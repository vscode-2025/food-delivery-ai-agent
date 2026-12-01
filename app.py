"""Streamlit frontend for the Foodie AI Support Agent - polished UI."""

import streamlit as st
from requests.exceptions import HTTPError
from datetime import datetime
from uuid import uuid4
from config import (
    DEMO_MODE, DEMO_PASSWORD, OFFLINE_DEMO, LLM_BASE_URL, LLM_API_KEY, LLM_MODEL,
    EMBEDDING_BASE_URL, EMBEDDING_API_KEY, EMBEDDING_MODEL, validate_api_url,
)

# ── Page config ───────────────────────────────────────────────────────
st.set_page_config(page_title="Foodie AI Support", page_icon="🍔", layout="wide")

# ── Custom CSS ────────────────────────────────────────────────────────
st.markdown("""
<style>
.stApp { background: #f7f8f5; }
[data-testid="stMainBlockContainer"] { max-width: 1440px; padding-top: 2rem; }
section[data-testid="stSidebar"] { background: #fff; border-right: 1px solid #e8ece6; }
section[data-testid="stSidebar"] [data-testid="stRadio"] label { padding: .3rem 0; }
.stButton > button, [data-testid="stFormSubmitButton"] button {
    border-radius: 12px; font-weight: 600; min-height: 2.8rem;
}
.stButton > button:hover { border-color: #16834b; color: #16834b; }
[data-testid="stForm"], [data-testid="stExpander"], [data-testid="stMetric"] {
    background: #fff; border: 1px solid #e9eee8; border-radius: 16px;
}
[data-testid="stForm"], [data-testid="stMetric"] { padding: 1.2rem; }
[data-testid="stChatMessage"] { border-radius: 16px; margin-bottom: .5rem; }
.brand { color: #167443; font-size: .78rem; font-weight: 800; letter-spacing: .12em; }
.hero, .uber-header {
    background: linear-gradient(120deg, #e6f4e9, #f8f7e9);
    border: 1px solid #dfeee0; border-radius: 22px;
    padding: 2rem 2.2rem; margin-bottom: 1rem;
}
.hero h1, .uber-header h1 { margin: .35rem 0 !important; font-size: 2.2rem !important; }
.hero p, .uber-header p { color: #53665b; margin: 0; }
.eyebrow { color: #16834b; font-size: .75rem; font-weight: 800; letter-spacing: .12em; }
.login-header { text-align: center; padding: 2rem 0 1rem; }
.login-header p { color: #657369; }
.uber-badge { background: #e4f6e8; color: #167443; padding: 4px 12px;
    border-radius: 20px; font-size: 12px; font-weight: 700; }
@media (max-width: 640px) {
    .hero { padding: 1.4rem; }
    .hero h1 { font-size: 1.65rem !important; }
}
</style>
""", unsafe_allow_html=True)



# ── Initialize vector store ───────────────────────────────────────────
if not DEMO_MODE:
    st.error("Demo mode is disabled. This project has no production authentication or business integration.")
    st.stop()
if st.get_option("server.address") not in ("127.0.0.1", "::1", "localhost"):
    st.error("The demo must bind to a loopback address and must not be publicly exposed.")
    st.stop()
if OFFLINE_DEMO:
    import offline_demo
    from conversation import respond

    try:
        offline_credentials = offline_demo.load_credentials()
    except (OSError, ValueError) as exc:
        st.error(f"Cannot load offline demo credentials: {exc}. Run `python offline_demo.py --create-credentials`.")
        st.stop()
    get_orders_by_customer = offline_demo.get_orders_by_customer
    st.warning(
        "OFFLINE DEMO: Rule-based responses and fictional orders. "
        "No API calls, reports, refunds, messages, or real support actions are made."
    )
else:
    from agent import process_message
    from memory import create_session
    from vectorstore import build_vectorstore
    from users_db import authenticate
    from orders_db import get_orders_by_customer
    from tickets_db import get_tickets_by_customer

    if not all(value.strip() for value in (DEMO_PASSWORD, LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, EMBEDDING_BASE_URL, EMBEDDING_API_KEY, EMBEDDING_MODEL)):
        st.error("Configure DEMO_PASSWORD and the LLM and embedding URLs, API keys, and models before starting the demo.")
        st.stop()
    try:
        validate_api_url(LLM_BASE_URL, "LLM_BASE_URL")
        validate_api_url(EMBEDDING_BASE_URL, "EMBEDDING_BASE_URL")
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    st.warning("LOCAL DEMO ONLY: All accounts share the configured demo password. Orders, refunds, driver messages and support are simulated; no real Uber Eats operations occur.")

    @st.cache_resource
    def init_vectorstore():
        return build_vectorstore()

    with st.spinner("Loading knowledge base..."):
        try:
            init_vectorstore()
        except HTTPError as exc:
            if exc.response is None or exc.response.status_code != 429:
                raise
            try:
                payload = exc.response.json()
            except ValueError:
                payload = None
            error = payload.get("error") if isinstance(payload, dict) else None
            quota_error = isinstance(error, dict) and any(
                error.get(key) in ("insufficient_quota", "credit_balance_exhausted")
                for key in ("code", "type")
            )
            if quota_error:
                st.error(
                    "The embedding provider reports that your API quota or credit is exhausted. "
                    "Check your provider's billing and usage limits, then reload the app."
                )
            else:
                st.error(
                    "The embedding provider is rate limiting requests (HTTP 429). "
                    "Wait a moment and reload, or check your provider's quota and usage limits."
                )
            st.stop()


def start_session(user_id):
    if OFFLINE_DEMO:
        return uuid4().hex
    return create_session(user_id)

# ── Session state defaults ────────────────────────────────────────────
for key, default in {
    "logged_in": False, "user": None, "session_id": None,
    "messages": [], "page": "chat", "pending_prompt": None, "pending_topic": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ═══════════════════════════════════════════════════════════════════════
# LOGIN SCREEN
# ═══════════════════════════════════════════════════════════════════════
if not st.session_state.logged_in:
    st.markdown("")  # spacer
    st.markdown("""
    <div class="login-header">
        <h1>🍔 Foodie AI Support</h1>
        <p>Sign in to get help with your orders</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        with st.form("login_form"):
            username = st.text_input("Username", placeholder="Enter your username")
            password = st.text_input("Password", type="password", placeholder="Enter your password")
            submitted = st.form_submit_button("Sign In", use_container_width=True)

        st.markdown("")
        if OFFLINE_DEMO:
            st.caption("Offline demo usernames: `demo01` through `demo10`. Passcodes are in `data/demo/offline_credentials.json`.")
        else:
            st.caption("**Demo accounts:** `samir` . `yuyan` . `jiaer` . `ce` . `junyan` . `demo`")

    if submitted:
        user = offline_demo.authenticate(username, password, offline_credentials) if OFFLINE_DEMO else authenticate(username, password)
        if user:
            st.session_state.logged_in = True
            st.session_state.user = user
            st.session_state.session_id = start_session(user["user_id"])
            st.session_state.messages = []
            st.session_state.pending_prompt = None
            st.session_state.pending_topic = None
            st.rerun()
        else:
            with col2:
                st.error("Invalid username or password.")
    st.stop()

# ═══════════════════════════════════════════════════════════════════════
# LOGGED IN - SIDEBAR
# ═══════════════════════════════════════════════════════════════════════
user = st.session_state.user


def ask_about_order(order_id):
    st.session_state.pending_prompt = f"Show me the details for order {order_id}"
    st.session_state.page = "chat"
    st.session_state.navigation = "chat"


def queue_prompt(prompt):
    st.session_state.pending_prompt = prompt


def open_case_chat(prompt):
    st.session_state.pending_prompt = prompt
    st.session_state.page = "chat"
    st.session_state.navigation = "chat"


with st.sidebar:
    st.markdown('<div class="brand">FOODIE AI / SUPPORT</div>', unsafe_allow_html=True)
    st.markdown("## Your support space")
    st.caption("Everything you need, in one place.")
    st.divider()
    st.markdown(f"### 👤 {user['full_name']}")
    st.caption(user['email'])
    if user["uber_one"]:
        st.markdown('<span class="uber-badge">✦ Uber One</span>', unsafe_allow_html=True)

    st.divider()

    pages = {"chat": "💬  Assistant"}
    if OFFLINE_DEMO:
        pages["cases"] = "🧩  Demo cases"
    pages.update({"orders": "📦  My orders", "tickets": "🎫  Support tickets", "account": "👤  Account"})
    st.session_state.page = st.radio(
        "Navigate", list(pages), index=list(pages).index(st.session_state.page),
        format_func=pages.get, label_visibility="collapsed", key="navigation",
    )

    st.divider()

    if st.session_state.page == "chat":
        st.caption(f"Session `{st.session_state.session_id}`")
        if st.button("✨ New Chat", use_container_width=True):
            st.session_state.session_id = start_session(user["user_id"])
            st.session_state.messages = []
            st.session_state.pending_prompt = None
            st.session_state.pending_topic = None
            st.rerun()
        st.caption("Ask about an order, delivery, refund, or support ticket.")

    st.divider()
    if st.button("🚪 Sign Out", use_container_width=True, type="secondary"):
        for k in ["logged_in", "user", "session_id", "messages", "page", "pending_prompt", "pending_topic"]:
            st.session_state[k] = {"logged_in": False, "user": None, "session_id": None, "messages": [], "page": "chat", "pending_prompt": None, "pending_topic": None}[k]
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════
# OFFLINE DEMO CASES
# ═══════════════════════════════════════════════════════════════════════
if OFFLINE_DEMO and st.session_state.page == "cases":
    st.markdown("""<div class="hero">
        <div class="eyebrow">OFFLINE SCENARIOS</div>
        <h1>Explore your demo cases</h1>
        <p>Four examples per account. Every contact and outcome is simulated.</p>
    </div>""", unsafe_allow_html=True)
    for case in offline_demo.get_cases(user["user_id"]):
        order_id, ticket_id = case["order_id"], case["ticket_id"]
        with st.container(border=True):
            st.subheader(case["category"])
            st.write(case["description"])
            st.caption(f"Demo order #{order_id}" + (f" · Ticket {ticket_id}" if ticket_id else ""))
            if case["category"] == "Missing order":
                st.button("Explore missing order", key=f"case_missing_{order_id}", on_click=open_case_chat,
                          args=(f"My order {order_id} never arrived",))
            elif case["category"] == "Food issue and refund":
                st.button("Explore food refund", key=f"case_refund_{order_id}", on_click=open_case_chat,
                          args=(f"Request a food refund for order {order_id}",))
            elif case["category"] == "Track order and contact driver":
                left, right = st.columns(2)
                with left:
                    st.button("Track demo order", key=f"case_track_{order_id}", on_click=open_case_chat,
                              args=(f"Track order {order_id}",))
                with right:
                    st.button("Simulate driver contact", key=f"case_driver_{order_id}", on_click=open_case_chat,
                              args=(f"Contact driver for order {order_id}",))
            else:
                left, right = st.columns(2)
                with left:
                    st.button("Track demo ticket", key=f"case_ticket_{ticket_id}", on_click=open_case_chat,
                              args=(f"Track ticket {ticket_id}",))
                with right:
                    st.button("Simulate agent contact", key=f"case_agent_{ticket_id}", on_click=open_case_chat,
                              args=(f"Contact agent for ticket {ticket_id}",))
    st.stop()


# ═══════════════════════════════════════════════════════════════════════
# ORDERS PAGE
# ═══════════════════════════════════════════════════════════════════════
if st.session_state.page == "orders":
    st.markdown("""<div class="hero">
        <div class="eyebrow">YOUR ORDER HISTORY</div>
        <h1>My orders</h1>
        <p>Find an order and get the help you need.</p>
    </div>""", unsafe_allow_html=True)

    orders = get_orders_by_customer(user["user_id"])
    listing, summary = st.columns([2.6, 1], gap="large")
    with summary:
        st.subheader("Order summary")
        st.metric("Total orders", len(orders))
        st.metric("In progress", sum(o["status"] == "In Progress" for o in orders))
        st.metric("Delivered", sum("Delivered" in o["status"] for o in orders))
        st.metric("Cancelled", sum("Cancel" in o["status"] for o in orders))
        st.caption("Counts are based on your local demo orders.")

    with listing:
        if not orders:
            st.info("No orders yet.")
            st.stop()
        filters, sorting = st.columns(2)
        with filters:
            status_filter = st.selectbox("Status", ["All"] + sorted(set(o["status"] for o in orders)))
        with sorting:
            sort_order = st.selectbox("Sort by", ["Newest first", "Oldest first"])
        search = st.text_input("Search orders", placeholder="Search by restaurant or order ID")
        filtered = [
            o for o in orders
            if (status_filter == "All" or o["status"] == status_filter)
            and search.strip().lower() in f"{o['restaurant']} {o['order_id']}".lower()
        ]
        if sort_order == "Oldest first":
            filtered.reverse()
        st.caption(f"Showing {len(filtered)} of {len(orders)} orders")
        if not filtered:
            st.info("No orders match your filters.")

        for o in filtered:
            with st.container(border=True):
                details, status = st.columns([2, 1])
                with details:
                    st.markdown(f"**{o['restaurant']}** · Order `#{o['order_id']}`")
                    st.caption(f"{o['order_time']} · ${o['total']}")
                    st.write(", ".join(o["items"]))
                with status:
                    st.markdown(f"**{o['status']}**")
                    st.caption(f"Delivered: {o['delivery_time'] or '—'}")
                with st.expander("View order details"):
                    st.markdown(f"**Address:** {o['address']}")
                    st.markdown(f"**Driver:** {o['driver']}")
                    st.markdown(f"**Payment:** {o['payment_method']}")
                    if o["rating"]:
                        st.markdown(f"**Rating:** {'⭐' * int(o['rating'])}")
                    if o["special_instructions"]:
                        st.markdown(f"**Notes:** {o['special_instructions']}")
                    if o["refund_status"]:
                        st.info(f"**Refund status:** {o['refund_status']}")
                st.button(
                    "Ask about this order", key=f"order_help_{o['order_id']}",
                    on_click=ask_about_order, args=(o["order_id"],),
                )
    st.stop()


# ═══════════════════════════════════════════════════════════════════════
# TICKETS PAGE
# ═══════════════════════════════════════════════════════════════════════
if st.session_state.page == "tickets":
    st.markdown("""<div class="uber-header">
        <h1>🎫 Support Tickets</h1>
        <p>Track your open and resolved issues</p>
    </div>""", unsafe_allow_html=True)

    tickets = offline_demo.get_tickets_by_customer(user["user_id"]) if OFFLINE_DEMO else get_tickets_by_customer(user["user_id"])
    if not tickets:
        st.info("No tickets in this read-only offline demo." if OFFLINE_DEMO else "No tickets yet. Report an issue via chat and a ticket will be created automatically.")
        st.stop()

    st.caption(f"{len(tickets)} ticket(s)")
    for t in tickets:
        emoji = {"Auto-Resolved": "✅", "Under Review": "⏳", "Investigating": "🔍", "Escalated to Agent": "📞", "Open": "🟡"}.get(t["status"], "📋")
        created = datetime.fromtimestamp(t["created_at"]).strftime("%b %d, %Y at %H:%M")
        with st.expander(f"{emoji}  `{t['ticket_id']}` - **{t['ticket_type']}**  .  Order #{t['order_id']}  .  {created}"):
            st.markdown(f"**Ticket:** `{t['ticket_id']}`")
            st.markdown(f"**Type:** {t['ticket_type']}")
            st.markdown(f"**Status:** {t['status']}")
            st.markdown(f"**Order:** #{t['order_id']}")
            st.markdown(f"**Created:** {created}")
            if t["details"]:
                for k, v in t["details"].items():
                    st.markdown(f"**{k.replace('_', ' ').title()}:** {v}")
            if t["resolution"]:
                st.info(f"**Simulated status:** {t['resolution']}")
            elif t["status"] == "Investigating":
                st.info("Simulated investigation; no real investigation is underway.")
            elif t["status"] == "Under Review":
                st.info("Simulated review; no real review is underway.")
            elif t["status"] == "Escalated to Agent":
                st.info("Simulated escalation; no specialist has been contacted.")
            if OFFLINE_DEMO:
                st.button("Simulate agent contact", key=f"ticket_agent_{t['ticket_id']}",
                          on_click=open_case_chat, args=(f"Contact agent for ticket {t['ticket_id']}",))
    st.stop()


# ═══════════════════════════════════════════════════════════════════════
# ACCOUNT PAGE
# ═══════════════════════════════════════════════════════════════════════
if st.session_state.page == "account":
    st.markdown("""<div class="uber-header">
        <h1>👤 My Account</h1>
        <p>Your profile and order statistics</p>
    </div>""", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Profile")
        st.markdown(f"**Name:** {user['full_name']}")
        st.markdown(f"**Email:** {user['email']}")
        st.markdown(f"**Phone:** {user['phone']}")
        st.markdown(f"**Address:** {user['default_address']}")
        if user["uber_one"]:
            st.markdown("**Uber One:** ✅ Active")
        else:
            st.markdown("**Uber One:** Not subscribed")
    with c2:
        st.markdown("### Payment Methods")
        for pm in user["payment_methods"]:
            st.markdown(f"💳 {pm}")

    st.divider()
    orders = get_orders_by_customer(user["user_id"])
    st.markdown("### Statistics")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Orders", len(orders))
    with c2:
        st.metric("Delivered", sum(1 for o in orders if "Delivered" in o["status"]))
    with c3:
        st.metric("Spent", f"${sum(float(o['total']) for o in orders):.0f}")
    with c4:
        ratings = [int(o["rating"]) for o in orders if o["rating"]]
        st.metric("Avg Rating", f"{sum(ratings)/len(ratings):.1f} ⭐" if ratings else "-")
    st.stop()


# ═══════════════════════════════════════════════════════════════════════
# CHAT PAGE
# ═══════════════════════════════════════════════════════════════════════
st.markdown("""<div class="hero">
    <div class="eyebrow">YOUR SUPPORT ASSISTANT</div>
    <h1>Let’s get your order sorted.</h1>
    <p>Questions about an order? We're here to help you find the next step.</p>
</div>""", unsafe_allow_html=True)
st.subheader(f"Hi {user['full_name'].split()[0]}, how can we help?")
st.caption("Choose a topic to start a conversation, or write your own message below.")

quick_actions = [
    ("📍 Track an order", "Where is my order?"),
    ("💰 Refund status", "Check my refund status"),
    ("📦 Missing order", "My order never arrived") if OFFLINE_DEMO else
    ("📦 Missing items", "I have missing items in my order"),
    ("🎫 Find a ticket", "Look up my support ticket"),
]
for column, (label, prompt) in zip(st.columns(4), quick_actions):
    with column:
        st.button(label, on_click=queue_prompt, args=(prompt,), use_container_width=True)

if OFFLINE_DEMO:
    with st.expander("Contact options (simulation only)"):
        driver, agent = st.columns(2)
        with driver:
            st.button("Simulate driver contact", key="chat_driver", on_click=queue_prompt,
                      args=("Contact driver",), use_container_width=True)
        with agent:
            st.button("Simulate agent contact", key="chat_agent", on_click=queue_prompt,
                      args=("Contact a real agent",), use_container_width=True)
        st.caption("No message is sent and no driver or agent is contacted.")

st.divider()
if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.markdown("Hi! Tell me what happened with your order, and I’ll help you find the next step.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "metadata" in msg and msg["metadata"].get("sources"):
            with st.expander("📚 Sources"):
                for src in msg["metadata"]["sources"]:
                    st.markdown(f"[{src['title']}]({src['url']})")

if OFFLINE_DEMO and st.session_state.messages:
    latest = st.session_state.messages[-1].get("metadata", {})
    for i, (label, prompt) in enumerate(latest.get("suggestions", [])):
        st.button(label, key=f"suggestion_{len(st.session_state.messages)}_{i}", on_click=queue_prompt, args=(prompt,))

chat_input = st.chat_input("Ask about orders, refunds, deliveries...")
user_input = st.session_state.pending_prompt or chat_input
st.session_state.pending_prompt = None
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner(""):
            if OFFLINE_DEMO:
                result, st.session_state.pending_topic = respond(
                    user_input, user["user_id"], st.session_state.pending_topic, offline_demo,
                )
            else:
                result = process_message(
                    st.session_state.session_id,
                    user_input,
                    customer_id=user["user_id"],
                )
        st.markdown(result["response"])

        # Subtle metadata
        intent_colors = {
            "track_order": "📍", "check_refund_status": "💰", "view_order_details": "📋",
            "contact_driver": "📱", "cancel_order": "❌", "report_missing_items": "📦",
            "report_wrong_items": "🔄", "report_delivery_problem": "🚗",
            "contact_support": "📞", "knowledge_question": "📖", "greeting": "👋",
            "lookup_ticket": "🔍", "followup": "↩️", "out_of_scope": "🚫",
            "guardrail_blocked": "🛡️", "clarification_needed": "❓",
            "apply_promo_code": "🏷️",
        }
        intent = result['intent']
        icon = intent_colors.get(intent, ".")
        eval_score = result.get('eval_score')
        eval_text = f" | eval: {eval_score}/5" if eval_score else ""
        with st.expander("Conversation details"):
            st.caption(f"{icon} {intent}{eval_text}")

        if result["sources"]:
            with st.expander("📚 Sources"):
                for src in result["sources"]:
                    st.markdown(f"[{src['title']}]({src['url']})")

    st.session_state.messages.append(
        {"role": "assistant", "content": result["response"], "metadata": result}
    )

    st.rerun()
