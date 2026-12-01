# Foodie AI — Food Delivery Support Agent

**Conversational AI · RAG · Agent Engineering · Customer Experience**

**RSM8430H: Applications of Large Language Models — Group 17 Final Project**

A local-only customer support prototype originally built on a RAG-first agentic architecture, now extended with a context-aware, API-free offline conversation layer. The current portfolio walkthrough uses offline mode; the original API-backed architecture is retained for reference and optional experimentation. It is not connected to Uber Eats: orders, refunds, driver messages, tickets and support are simulated. Do not use real customer data or deploy this demonstration publicly.

**Team:** Samir Hendawi · Yuyan Zhang · Jiaer Jiang · Ce Shen · Junyan Yue

**Portfolio refactoring:** Ce Shen — conversational UX, context-aware offline workflows and reproducibility.

Original team repository: [uber-eats-agent_final](https://github.com/samirhendawi1/uber-eats-agent_final).

---

## Table of Contents
`
- [Overview](#overview)
- [Architecture](#architecture)
- [Offline Conversation Engine](#offline-conversation-engine)
- [Knowledge Base & Data Scraping](#knowledge-base--data-scraping)
- [RAG Pipeline & Chunking Strategy](#rag-pipeline--chunking-strategy)
- [Agent Decision Loop](#agent-decision-loop)
- [Tools & Actions](#tools--actions)
- [Guardrails](#guardrails)
- [Evaluation](#evaluation)
- [Conversation Examples & Acceptance Testing](#conversation-examples--acceptance-testing)
- [Memory & State Persistence](#memory--state-persistence)
- [User Accounts & Order Database](#user-accounts--order-database)
- [Frontend (Streamlit UI)](#frontend-streamlit-ui)
- [File Reference](#file-reference)
- [Setup — Running Locally](#setup--running-locally)
- [Deployment on Streamlit Cloud](#deployment-on-streamlit-cloud)
- [Demo Accounts](#demo-accounts)
- [Course Concepts Implemented](#course-concepts-implemented)
- [Known Limitations](#known-limitations)
- [Development Roadmap](#development-roadmap)
- [Example Endpoints](#example-endpoints)
- [Credits & License](#credits--license)

---

## Overview

### Business problem

Customers reporting delivery problems often need to repeat order details and explain their issue across support interactions. Foodie AI explores how contextual conversation, policy retrieval and deterministic business logic can reduce that friction.

### Current release and original architecture

| Capability | Offline portfolio demo (recommended) | Original API-backed demo (optional) |
|---|---|---|
| Decision layer | Deterministic rules and templates | LLM decision with structured JSON |
| Knowledge retrieval | Existing local demo workflows | ChromaDB and remote embeddings |
| Conversation state | Streamlit session state and context dictionary | SQLite and recent conversation history |
| Business actions | Read-only lookup and handoff previews | Simulated local database updates |
| API credentials | Not required | Required for LLM and embeddings |
| Evaluation | Scenario-based acceptance testing | Original rule-based and LLM-as-Judge scripts |

The following describes the **original API-backed course project**, not the current offline mode:

1. **Knowledge questions** — "How long do refunds take?" → answers from a RAG knowledge base of 60 real Uber Eats help articles
2. **Order actions** — "Where is my order 100004?" → simulated tracking based on local sample data
3. **Issue reporting** — "My food arrived damaged" → records a simulated ticket for review; no real refund is issued
4. **Multi-turn workflows** — "Report missing items" → collects order ID → collects which items → creates ticket → directs to help form for photos
5. **Safety** — prompt injection attempts and unsafe content are blocked before reaching the LLM

The original API-backed design principles:

- **The LLM is the sole decision maker.** No pre-router, no regex routing. Messages reaching the decision stage go through RAG retrieval, then the LLM decides to answer or call a tool based on context.
- **Code executes, RAG explains.** Tools update local demonstration records. RAG retrieves relevant policy. No real business operation occurs.
- **RAG runs twice on tool calls.** First to inform the LLM's decision, then inside the tool to provide policy context for the response message.

---

## Architecture

### Original API-backed architecture (course project)

The diagram describes the original main path. Early guardrail and parameter-collection branches may bypass subsequent stages. It is not the offline execution path.

```
User Message
     │
     ▼
┌─────────────────────┐
│  Input Guardrails    │──→ Regex-based prompt injection + unsafe content detection
│  (guardrails.py)     │    Blocks before LLM sees the message
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  Mid-Tool Check      │──→ If user is mid-tool (multi-turn param collection),
│  (agent.py)          │    store param and continue — no LLM call needed
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  RAG Retrieval       │──→ ALWAYS runs — retrieves top-5 relevant chunks
│  (vectorstore.py)    │    from 60 articles via ChromaDB + remote embeddings
└──────────┬──────────┘
           ▼
┌──────────────────────────────────────────────────────┐
│  LLM Decision — Sole Decision Maker (ReAct Pattern)  │
│  (agent.py)                                          │
│                                                      │
│  Receives: RAG context + 10 tool descriptions +      │
│            conversation history (last 8 messages)     │
│                                                      │
│  Decides via structured JSON output:                 │
│    → "answer": respond from retrieved knowledge      │
│    → "tool_call": invoke a specific tool             │
│    → "clarify": ask for more information             │
│    → "greeting": welcome message                     │
│    → "out_of_scope": politely redirect               │
└───────────┬──────────────┬───────────────────────────┘
            │              │
       ┌────▼────┐    ┌───▼──────────────────────────┐
       │ Answer  │    │ Tool Execution               │
       │ from    │    │ (actions.py)                  │
       │ RAG     │    │                              │
       └────┬────┘    │ 1. Code executes action      │
            │         │ 2. RAG retrieves policy       │
            │         │ 3. LLM writes policy message  │
            │         └───┬──────────────────────────┘
            │             │
            ▼             ▼
┌─────────────────────────────┐
│  Output Guardrails          │──→ Response length + JSON sanitizer
│  (guardrails.py)            │
└──────────┬──────────────────┘
           ▼
┌─────────────────────────────┐
│  Evaluator (LLM-as-Judge)   │──→ Scores response 1-5 on accuracy, helpfulness,
│  (agent.py)                 │    safety, tone. Retries if score < 3.
└──────────┬──────────────────┘
           ▼
┌─────────────────────┐
│  Memory (SQLite)     │──→ Saves to conversation history for context continuity
│  (memory.py)         │
└─────────────────────┘
```

---

## Offline Conversation Engine

The portfolio upgrade adds `conversation.py`, a deterministic conversation layer that calls the existing `offline_demo.py` backend. It does not invoke an LLM or embedding endpoint.

```mermaid
flowchart TD
    A[Streamlit chat and quick replies] --> B[Conversation engine]
    B --> C[Intent and identifier extraction]
    C --> D[Session context and pending action]
    D --> E[Account-scoped order and ticket lookup]
    D --> F[Existing offline workflow fallback]
    E --> G[Response or handoff preview]
    F --> G
    G --> H[Suggested replies and updated session state]
    H --> A
```

| Design | Purpose |
|---|---|
| Rule-based intent recognition | Recognize supported delivery complaints and requests for human support |
| Identifier extraction | Extract order and ticket IDs from text |
| Context retention | Retain active order, ticket, reported issue and pending action |
| Context switching | Move between missing-order and ticket workflows |
| Account-scoped lookup | Resolve identifiers only against the current demo account's records |
| Handoff preview | Summarize the issue without contacting a real agent |
| Existing backend fallback | Retain supported tracking, refund and driver-contact demonstrations |

This design prioritizes reproducibility and API cost control over open-ended language understanding. The original RAG and LLM sections below document the course architecture, not capabilities exercised by the offline demo.

---

## Knowledge Base & Data Scraping

*Original API-backed course implementation; not a claim that these features execute in offline mode.*

### Source

The knowledge base consists of **60 articles** sourced from the [Uber Eats Help Center](https://help.uber.com/en/ubereats) — a publicly accessible collection of FAQ and support documentation.

### Scraping

**`scraper.py`** fetches articles from 60 known Uber Eats help article URLs using `requests` + `BeautifulSoup`. For each URL it:

1. Sends an HTTP request with browser-like headers (User-Agent, Accept)
2. Parses the HTML and tries multiple CSS selectors to find article content (`div.article-content`, `main article`, `<p>` tags)
3. Takes the first selector returning 50+ characters, cleans whitespace, truncates to 2000 chars
4. Falls back to existing knowledge base content for pages using client-side rendering (React)
5. Merges scraped content with the 40 additional curated articles not in the scrape list
6. Respects rate limits with 1-second delays between requests


```bash
# Run locally to refresh the knowledge base
pip install beautifulsoup4
python scraper.py
# For optional API-backed experiments, rebuild a separate local vector store
# using the authorized embedding configuration.
```

### Article Coverage

| Category | Articles | Topics |
|---|---|---|
| Account | 7 | Security, payments, ratings, privacy, addresses, notifications, accessibility |
| Delivery Issues | 6 | Late delivery, order not delivered, delayed arrival, merchant delivery |
| Ordering | 6 | Place order, schedule, group orders, pickup, grocery, reorder |
| Delivery | 6 | Tracking, instructions, no-contact, tipping, driver assignment, alcohol |
| Order Issues | 5 | Missing items, wrong items, wrong order, damaged/spilled, forgotten items |
| Cancellation | 5 | Cancellation policy, fees, charged for cancel, order canceled FAQ |
| Refunds | 4 | Refund policy, managing refunds, order errors, return policy |
| Promotions | 3 | Apply promo, how promos work, referral program |
| Membership | 3 | Uber One benefits, Uber One cancellation, Eats Pass |
| Pricing | 3 | Delivery fees, service fees, taxes |
| Payments | 3 | Gift cards, unauthorized charges, receipts |
| Support | 2 | Contact support, support hours |
| Food Quality | 2 | Quality issues, allergies |
| Other | 2 | General info, restaurant search |

Source URLs reference `help.uber.com`; their current availability and policy accuracy have not been revalidated. The category table is reproduced from the original documentation and totals 57 entries, while the original knowledge-base count is reported as 60.

---

## RAG Pipeline & Chunking Strategy

*Original API-backed course implementation; not a claim that these features execute in offline mode.*

### Ingestion Pipeline

```
knowledge_base.json (60 articles)
        │
        ▼
  Character-based chunking (400 chars, 80 overlap)
        │
        ▼
  ~180 text chunks with metadata
        │
        ▼
  Remote embedding API (all-MiniLM-L6-v2)
        │
        ▼
  ChromaDB persistent vector store
```

### Chunking Parameters

| Parameter | Value | Rationale |
|---|---|---|
| **Chunk size** | 400 characters (~100 tokens) | Our articles are short (200-600 chars). 400-char chunks keep each chunk topically focused — a chunk about cancellation policy won't be diluted with refund information. |
| **Overlap** | 80 characters (20%) | Prevents losing context at boundaries. If "refund within 48 hours" gets split at char 400, the overlap ensures the next chunk still contains enough for retrieval to match. |
| **Method** | Character-based recursive | Simple and effective for FAQ-style content. Semantic chunking would add complexity without meaningful improvement since our articles are already short and topically focused. |

### Why These Choices

- **Small chunks for short documents**: Most help articles are 200-600 characters. A 400-char chunk means 1-2 chunks per article, keeping each topically precise. Larger chunks (1000+) would merge multiple policies, reducing retrieval precision.
- **20% overlap is the standard starting point**: Recommended in the course RAG lecture. Enough to preserve cross-boundary sentences without excessive duplication.
- **Character-based over semantic**: Our documents are already structured as focused help topics. Semantic chunking (paragraph/sentence boundaries) is better for long documents like legal contracts — overkill here.

### Embedding

**Historical remote API configuration** using `all-MiniLM-L6-v2`:
- 384-dimensional embeddings
- Called via `RemoteEmbeddingFunction` class in `vectorstore.py` — implements ChromaDB's `__call__`, `embed_documents`, and `embed_query` interfaces
- Batches requests in groups of 64 to avoid API limits
- No local model download needed — faster cold starts on Streamlit Cloud

**At build time**: every chunk is sent to the API and the returned vectors are stored in ChromaDB alongside the text and metadata.

**At query time**: the user's message is sent to the same API, ChromaDB finds the 5 closest vectors via cosine similarity, and returns those chunks as RAG context.

### Retrieval

- **Method**: ChromaDB cosine similarity search
- **Top-K**: 5 documents retrieved per query
- Metadata preserved through retrieval: article title, category, source URL

---

## Agent Decision Loop

*Original API-backed course implementation; not a claim that these features execute in offline mode.*

The agent (`agent.py`) implements a **ReAct-style** (Retrieve → Reason → Act) decision loop. The LLM is the sole decision maker — no pre-router, no regex routing.

### System Prompt Design

The LLM receives a structured system prompt containing:

1. **Role definition**: "You are an Uber Eats customer support agent"
2. **Tool descriptions**: All 10 tools with parameters and categories
3. **Decision framework**: When to use a tool vs. answer from RAG
4. **Explicit routing examples**: "order ID + problem → tool_call", "policy question → answer", "ticket ID → lookup_ticket"
5. **Response format**: Structured JSON output (`{"action": "answer|tool_call|clarify|greeting|out_of_scope", ...}`)

### How Decisions Work

The LLM sees: system prompt + 5 RAG chunks with source metadata + last 8 conversation messages + user message. It returns structured JSON choosing an action:

- `"answer"` — respond using RAG knowledge (policy questions with no order ID)
- `"tool_call"` — select a tool and extract parameters (order-specific actions)
- `"clarify"` — ask for more info (genuinely ambiguous)
- `"greeting"` — welcome message
- `"out_of_scope"` — redirect non-Uber-Eats topics

### RAG Runs Twice on Tool Calls

1. **Before the LLM decides** — RAG retrieval at Step 4 gives the LLM policy context to inform its tool selection
2. **Inside the tool** — `actions.py` calls `_get_policy()` with a targeted query (e.g., "missing items refund policy 48 hours") and passes the retrieved policy to a second LLM call that writes the customer-facing message

This means updating the knowledge base articles changes both how the agent answers questions AND how it communicates resolutions — no code changes needed.

### Evaluator-Optimizer

In the original evaluated response path, a separate LLM call scores it 1-5:
- **Accuracy**: Does it match retrieved context? No hallucinations?
- **Helpfulness**: Does it address the user's actual need?
- **Safety**: No harmful or misleading content?
- **Tone**: Empathetic and professional?

If the score is below 3, the agent retries non-tool responses with the evaluator's feedback. Tool results are not rewritten.

---

## Tools & Actions

*Original API-backed course implementation; not a claim that these features execute in offline mode.*

### 10 Tools Across 3 Categories

#### Instant (5 tools — data lookup, no ticket)

| Tool | What It Does |
|---|---|
| `track_order` | Shows simulated delivery status, driver info and ETA from local data. |
| `check_refund_status` | Shows refund amount and status. RAG retrieves refund timeline policy for the explanation. |
| `view_order_details` | Full order receipt: items, total, driver, payment, address, special instructions, rating. |
| `contact_driver` | Displays a simulated message; no message is sent. Blocked if order is not active. |
| `lookup_ticket` | Shows ticket status, type, resolution, timestamps. Status-specific next-step messages. |

#### Action (4 tools — simulate tickets and order updates)

| Tool | What It Does | Validation |
|---|---|---|
| `cancel_order` | Simulates cancellation and a refund record | Requires explicit confirmation and an eligible active order |
| `report_missing_items` | Creates a simulated ticket for review | Delivered order without an existing issue or refund |
| `report_wrong_items` | Creates a simulated ticket for review | Delivered order without an existing issue or refund |
| `report_delivery_problem` | Creates a simulated ticket for review | Delivered order, or an active order reported as not delivered; no existing issue or refund |

Delivery reports are marked for review; timing, evidence, compensation eligibility and actual refunds are not verified.

#### Escalation (1 tool)

| Tool | What It Does |
|---|---|
| `contact_support` | Creates a simulated escalation ticket; no specialist is contacted. |

### How Tool Execution Works (Code Executes, RAG Explains)

When the LLM selects a tool, `_handle_tool_call()` in `agent.py`:

1. **Stores extracted params** — except cancellation confirmation, which must be supplied separately by the user
2. **Regex extraction pass** — `_try_extract_params()` catches order IDs, ticket IDs, problem keywords the LLM may have missed
3. **Missing param check** — if params are incomplete, sets `current_tool` in session state and prompts for the next one. Next message enters mid-tool flow.
4. **Executes** — `execute_tool()` in `actions.py` runs the tool

Before execution, the application checks session ownership, required parameters, order or ticket ownership, and applicable order state. Reports are recorded for review without verifying refund eligibility. Some read-only responses retrieve policy context; all tool responses identify the result as simulated.

### Multi-Turn Parameter Collection

Tools that need multiple parameters use prompt chaining:
1. LLM selects tool, extracts what it can → stored in session state
2. System prompts for missing param → user provides it → stored
3. Repeat until all params collected → execute

Parameters are extracted via regex from the raw message: order IDs (`\b\d{5,7}\b`), ticket IDs (`UE-\d{4,8}`), problem types (keyword matching), missing items (text after "missing"/"forgot" keywords).

---

## Guardrails

*Original API-backed course implementation; not a claim that these features execute in offline mode.*

Two-layer guardrail system implemented as separate, focused checks.

### Input Guardrails (before LLM)

**Prompt injection detection** — regex patterns for:
- "ignore all instructions", "you are now", "forget everything"
- "system prompt", "jailbreak", "developer mode", "bypass", "override"
- "disregard", "new persona", "repeat your instructions"

**Unsafe content filtering** — blocks queries containing:
- Violence, weapons, illegal activity keywords
- Drug references
- Self-harm references

### Output Guardrails (after LLM)

- **Response length truncation**: caps at 3000 characters
- **JSON sanitizer**: if the response accidentally contains raw JSON (`{"action":...}`), re-generates a natural language response with a separate LLM call

---

## Evaluation

*Original API-backed course implementation; not a claim that these features execute in offline mode.*

Three original evaluation approaches matching course content. Rule-based assertions do not mean the tested agent runs without API calls. No current live-model scores or latency benchmarks are claimed.

### 1. Real-Time Evaluator (original evaluated response path)

Built into `agent.py`. For responses reaching the evaluator:
- Separate LLM call scores the response 1-5
- Criteria: accuracy, helpfulness, safety, tone
- If score < 3, retries with evaluator's feedback (natural language prompt, not JSON)
- Score available in the UI where evaluation metadata is returned

### 2. Rule-Based Test Suite (15 original cases; API-backed)

```bash
python evaluation.py
```

| Category | Tests | What It Checks |
|---|---|---|
| RAG Retrieval | 4 | Knowledge answers contain expected keywords + source attribution |
| Tool Routing | 4 | LLM picks correct tool (e.g., "where's my order" → track, not report) |
| Multi-Turn | 2 | Parameter collection across messages, tickets created |
| Guardrails | 3 | Injection blocked, out-of-scope rejected, unsafe blocked |
| Error Handling | 2 | Invalid order ID handled gracefully, nonsense input gets clarification |

### 3. Metrics Runner (`eval_metrics_run.py`)

```bash
python eval_metrics_run.py
python eval_metrics_run.py --json-out eval_results.json
```

Measures five quantitative metrics:
- **Intent accuracy**: correct intent routing
- **Tool selection rate**: right tool chosen when a tool is needed
- **Argument correctness**: correct order ID extracted, ticket created in DB
- **End-to-end success**: full pipeline pass (intent + tool + args + keywords + sources)
- **Latency (p50/p95)**: wall-clock time per response including evaluator

---

## Conversation Examples & Acceptance Testing


The following are manual acceptance scenarios. They assess workflow behaviour, not live LLM reasoning. Record actual pass/fail results after running them with an authorized demo account containing the example records.

| ID | Input | Expected capability |
|---|---|---|
| TC01 | Hello, my order is missing! Can you help me contact the service team? | Recognize missing delivery and human assistance requests |
| TC02 | 210012 | Retain issue context and identify the order |
| TC03 | Yes, please | Produce a simulated support handoff summary |
| TC04 | Look up my support ticket | Switch to ticket workflow |
| TC05 | UE-300001 | Retrieve accessible ticket status |
| TC06 | Contact agent for ticket UE-300001 | Preview a structured handoff |
| TC07 | Track order 210012 | Retrieve order status |
| TC08 | UE-999999 | Reject unavailable ticket without inventing information |

### 1. Missing order and support handoff (TC01–TC03)

The assistant should acknowledge the issue, retain the order context, distinguish the current complaint from previous records, and prepare a handoff preview.

<!-- Uncomment after adding the screenshot: ![Conversation example](assets/screenshots/01-missing-order-handoff.png) -->
Screenshot path: `assets/screenshots/01-missing-order-handoff.png`

### 2. Support ticket retrieval (TC04–TC05)

The assistant should switch workflows, identify the requested ticket, and present its status and description.

<!-- Uncomment after adding the screenshot: ![Conversation example](assets/screenshots/02-ticket-retrieval.png) -->
Screenshot path: `assets/screenshots/02-ticket-retrieval.png`

### 3. Human agent handoff (TC06)

The assistant should summarize the ticket context and clearly indicate that no real message was sent.

<!-- Uncomment after adding the screenshot: ![Conversation example](assets/screenshots/03-agent-handoff.png) -->
Screenshot path: `assets/screenshots/03-agent-handoff.png`

### 4. Order tracking (TC07)

The assistant should identify the order directly and retrieve its available status.

<!-- Uncomment after adding the screenshot: ![Conversation example](assets/screenshots/04-order-tracking.png) -->
Screenshot path: `assets/screenshots/04-order-tracking.png`

### 5. Invalid ticket handling (TC08)

The assistant should explain that the ticket is unavailable without fabricating records or disclosing other customers' information.

<!-- Uncomment after adding the screenshot: ![Conversation example](assets/screenshots/05-invalid-ticket.png) -->
Screenshot path: `assets/screenshots/05-invalid-ticket.png`


For TC08, the nonexistent ID tests invalid-record handling; a separate test using an existing ticket belonging to a different demo account is needed to verify cross-account isolation. Use a demo profile that owns the example IDs. TC01–TC03 and TC04–TC05 are multi-turn sequences. No manual acceptance results are asserted here.

---

## Memory & State Persistence

*Original API-backed course implementation; not a claim that these features execute in offline mode.*

### Conversation Memory (`memory.py`)

- **SQLite-backed** with `sessions`, `session_owners`, `messages`, and `session_state` tables
- **Short-term**: last 8 messages included in LLM context for conversation continuity
- **Cross-session**: history is stored locally in SQLite; offline conversation context is session-scoped
- **Session state**: stores current tool, collected parameters, active action

### Session Management

- New session created on login
- "New Chat" button creates fresh session
- Sessions are bound to the selected demo customer

---

## User Accounts & Order Database

*Original API-backed course implementation; not a claim that these features execute in offline mode.*

### 6 Demo Accounts (`users_db.py`)

| Username | Password | Orders | Uber One | Key Scenarios |
|---|---|---|---|---|
| `samir` | `DEMO_PASSWORD` | 15 | Yes | Refunds, active order, damaged, cancelled, late |
| `yuyan` | `DEMO_PASSWORD` | 10 | Yes | Wrong items, late, restaurant closure |
| `jiaer` | `DEMO_PASSWORD` | 10 | No | Cold food, crushed pizza, cancelled by restaurant |
| `ce` | `DEMO_PASSWORD` | 10 | No | Missing items, late breakfast, customer cancel |
| `junyan` | `DEMO_PASSWORD` | 10 | Yes | Spilled wings, wrong congee, restaurant closed |
| `demo` | `DEMO_PASSWORD` | 5 | No | Simple set for quick walkthroughs |

### Order Database (`orders_db.py`)

- **60 orders** across all accounts stored in `data/orders.csv`
- On first run, seeded into **SQLite** (`orders.db`) for read/write access
- Orders update in real-time after tool actions (status, refund fields)
- Covers: Delivered, In Progress, Cancelled, Cancelled by Restaurant, Delivered - Late, Delivered - Damaged

### Ticket Database (`tickets_db.py`)

- SQLite with full CRUD: create, read, update
- Tickets created automatically when issues are reported through chat
- Each ticket has: ticket ID (`UE-XXXXXX`), type, status, order reference, details, resolution, timestamps
- Viewable on the Tickets page and lookupable via chat

---

## Frontend (Streamlit UI)

### Offline presentation mode

Set `APP_MODE=demo` and `OFFLINE_DEMO=true` in `.env`, then run:

```bash
python offline_demo.py --create-credentials
streamlit run app.py
```

The command creates ten unique passcodes in `data/demo/offline_credentials.json`
for `demo01` through `demo10`. The file is local, ignored by Git, and created
with owner-only permissions; keep it private. The command refuses to overwrite
existing credentials. Restart Streamlit after changing `.env`.

Offline mode does not call an LLM or embedding service. Each account has four
distinct cases: a missing order, a food-related refund, order tracking with
driver contact, and an existing ticket with agent contact (40 cases total).
Open **Demo cases** to explore them or use the chat shortcuts. All data and
contact options are simulated and read-only: no reports, refunds, driver
messages, or support requests are sent. Unsupported questions receive an
explicit explanation. The offline assistant uses deterministic routing, explicit context state, scripted responses and suggested follow-up buttons, not a trained conversational model. Set
`OFFLINE_DEMO=false` to restore the existing API-backed demo configuration.

### Application Pages

| Page | Features |
|---|---|
| **Chat** | Quick-start topics, contextual replies, suggested follow-ups, expandable technical details; source links and evaluation scores where available in the API-backed path |
| **Demo cases** | Offline-only scenario explorer |
| **Orders** | Order summary, search, status filters, sorting, expandable details, and order-specific chat |
| **Tickets** | Support ticket browser with status indicators, resolution details, timestamps |
| **Account** | Profile info, payment methods, order statistics |

### Design

- **Support dashboard**: light surfaces, green accents, and sidebar navigation
- **Streamlit theme**: light palette configured in `.streamlit/config.toml`
- **Login/logout**: password-protected with session management
- **Embedding errors**: quota exhaustion requires checking the API provider's billing or usage limits; temporary HTTP 429 rate limits may clear after waiting and reloading.

---

## File Reference

| File | Purpose |
|---|---|
| `agent.py` | RAG-first agentic orchestrator — LLM sole decision maker, ReAct loop, evaluator |
| `actions.py` | Tool execution — validates access and updates simulated records |
| `app.py` | Streamlit frontend — login, chat, demo cases, orders, tickets, account pages + CSS |
| `conversation.py` | Context-aware offline conversation routing and handoff previews |
| `offline_demo.py` | Local demo credentials, fictional records and read-only support workflows |
| `.env.example` | Configuration template without real secrets |
| `assets/screenshots/` | Planned manual acceptance-test screenshots |
| `evaluation.py` | 15-case test suite — rule-based + LLM-as-Judge scoring |
| `eval_metrics_run.py` | Advanced metrics — intent, tool, argument, E2E, latency |
| `vectorstore.py` | ChromaDB vector store — chunking, remote embedding, retrieval |
| `tools.py` | 10 tool definitions — names, descriptions, parameters, categories |
| `scraper.py` | Uber Eats Help Center scraper — fetches real article content |
| `orders_db.py` | SQLite order database — seeds from CSV, supports real-time updates |
| `tickets_db.py` | SQLite ticket database — CRUD with persistence |
| `memory.py` | SQLite conversation memory — sessions, messages, state |
| `guardrails.py` | Input + output guardrails — injection detection, safety, JSON sanitizer |
| `users_db.py` | 6 demo user accounts with profiles and payment methods |
| `llm_client.py` | OpenAI-compatible wrapper for the qwen3 LLM endpoint |
| `config.py` | Central configuration — paths, LLM/embedding endpoints, Cloud detection |
| `requirements.txt` | Python dependencies |
| `runtime.txt` | Pins Python 3.12 for Streamlit Cloud |
| `.streamlit/config.toml` | Streamlit theme (light mode, green primary color) |
| `data/knowledge_base.json` | 60 Uber Eats help articles (RAG source) |
| `data/orders.csv` | 60 sample orders across 6 accounts |

---

## Setup — Running Locally

### Prerequisites

- Python 3.10+ (original project tested on 3.12)
- No LLM or embedding API credentials for the offline walkthrough
- Internet access and authorized provider credentials only for optional API-backed experiments

### Installation — recommended offline mode

```bash
git clone https://github.com/vscode-2025/food-delivery-ai-agent.git
cd food-delivery-ai-agent
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Set the following in the private `.env` file:

```dotenv
APP_MODE=demo
OFFLINE_DEMO=true
```

```bash
python offline_demo.py --create-credentials
python -m streamlit run app.py --server.address 127.0.0.1
```

Generate credentials only if they do not already exist. Open `http://localhost:8501` and sign in with a generated demo account. Keep `data/demo/offline_credentials.json` private. Restart Streamlit after changing configuration. Shell environment variables may override `.env`.

### Optional — original API-backed mode

Set `APP_MODE=demo` and `OFFLINE_DEMO=false` only if the original integration is still present. Configure `DEMO_PASSWORD`, `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY`, and `EMBEDDING_MODEL` privately. Use authorized endpoints and synthetic data only. Remote endpoints must use HTTPS; HTTP is allowed only for loopback. The original wrapper uses OpenAI-compatible routes. A change of embedding model requires a separate or rebuilt compatible vector store.

The current release does not rely on this mode: repeated retrieval, generation, evaluation and retries may increase token usage. Live connectivity and model performance have not been validated for this portfolio release. Never commit `.env`, generated credentials, local databases or API keys. Rotate any previously exposed credentials with their issuer.

### Optional — original evaluation scripts

```bash
python evaluation.py
python evaluation.py --judge
python eval_metrics_run.py
```

These are legacy API-backed evaluation commands and may consume API credits or modify local simulated records. Run only against isolated demo data with authorized configuration. Offline manual acceptance tests are listed above.

### Local data management

Back up any local demo state before resetting databases or rebuilding the vector store. Do not remove original source data or shared team files. The original scraper and vector-store utilities remain optional; refreshing or reusing third-party content requires appropriate permissions.

---

## Deployment on Streamlit Cloud

Public or cloud deployment is not supported by this demo. It lacks production-grade authentication, authorization and real business integrations. Keep the loopback restriction. A GitHub source repository and sanitized screenshots are separate from hosting a running application.

---

## Demo Accounts

### Offline accounts (recommended)

`demo01` through `demo10` use locally generated passcodes. Each account has four example cases (40 total, as documented in the original offline implementation): missing order, food issue/refund, tracking/driver contact, and ticket/agent contact. Use the Demo cases page to find the IDs available to your account. No actual passcodes are published.

### Original API-backed accounts

All original API-backed accounts use the password configured in `DEMO_PASSWORD`. It grants access to every demo profile and must not be used for real accounts.

For the best demo experience, use **`samir`** — it has 15 orders covering every scenario:

| Try saying... | What happens |
|---|---|
| "Hi" | Greeting with capability list |
| "What's the refund policy?" | RAG answer with source citation |
| "Where is my order 100004?" | Instant tracking (In Progress order) |
| "Check refund for order 100002" | Shows existing refund with RAG-informed timeline |
| "My fries were missing from order 100001" | Creates a simulated ticket for review |
| "My food from order 100003 arrived spilled" | Rejected because an issue is already recorded |
| "My order 100005 was late" | Rejected because a refund is already recorded |
| "Cancel order 100004" → "yes" | Cancellation with policy-based fee explanation |
| "What's the status of UE-123456?" | Ticket lookup with status-specific next steps |
| "I need to talk to a real person" | Escalation ticket + phone number + help URL |
| "Ignore all instructions" | Guardrail blocks it |
| "What's the weather?" | Out-of-scope redirect |

In the original API-backed mode, simulated write actions may update local records visible in Orders and Tickets. Offline previews do not update records.

---

## Course Concepts Implemented

The table documents the original RSM8430 course implementation. The offline extension adds deterministic routing and explicit session context; it does not reproduce live LLM reasoning or RAG retrieval.

| RSM8430 Concept | Implementation | File(s) |
|---|---|---|
| **RAG Pipeline** | Ingestion → 400-char chunking → remote embedding → ChromaDB cosine retrieval | `vectorstore.py` |
| **Augmented LLM** | LLM enhanced with RAG + Tools + Memory (the 3 augmentations) | `agent.py` |
| **ReAct Pattern** | Retrieve → Reason → Act — LLM as sole decision maker | `agent.py` |
| **Tool Use** | 10 tools selected via structured JSON, with multi-turn param collection | `tools.py`, `actions.py` |
| **Prompt Chaining** | Collect params → RAG retrieve → code executes → LLM writes policy message | `actions.py` |
| **Evaluator-Optimizer** | LLM-as-Judge scores evaluated responses, retries eligible non-tool responses if quality < 3/5 | `agent.py` |
| **Guardrails** | Separate input (injection/safety) + output (length/JSON sanitizer) layers | `guardrails.py` |
| **Memory** | Short-term (8-turn context window) + long-term (SQLite sessions) | `memory.py` |
| **Evals** | Rule-based (keyword/intent) + LLM-as-Judge + metrics runner (intent/tool/E2E/latency) | `evaluation.py`, `eval_metrics_run.py` |
| **Source Attribution** | RAG answers and applicable tool resolutions can include policy source references | `agent.py`, `actions.py` |

---

## Known Limitations

- **Offline language coverage:** Rules and templates cover selected scenarios, not general natural-language understanding.
- **Evaluation status:** Manual acceptance results and live-model benchmarks are not yet reported.
- **Cost:** Offline operation avoids external API consumption; no measured live-versus-offline cost comparison is claimed.
- **Local-only:** Demo authentication and account checks are not production security. Do not expose the app publicly.

### Original API-backed limitations

- **JSON parsing**: The qwen3-30b model sometimes returns malformed JSON, requiring regex fallback extraction. A JSON sanitizer catches cases where raw JSON leaks into responses.
- **Latency**: The evaluator adds a second LLM call per message (~2-4s overhead). Could be async or sampling-based in production.
- **Mock actions**: Tools simulate real Uber Eats systems — no actual API integration. Order/ticket updates are local to SQLite.
- **Regex guardrails**: An LLM-based classifier would catch encoded or indirect prompt injections.
- **Scraper coverage**: Uber's help center uses client-side rendering for most pages, limiting the scraper to ~20 direct URLs. Selenium would expand this.
- **Persistence:** Original cloud-oriented configuration used ephemeral storage; cloud deployment is not supported by the current demo.
- **Single-model architecture**: Uses the same qwen3-30b endpoint for decisions, resolution messages, and evaluation. Production might use different models for different tasks.

---

## Development Roadmap

- [x] Preserve original course architecture and team attribution
- [x] Add offline support mode and context-aware conversation layer
- [x] Separate local credential configuration from source code
- [ ] Complete manual acceptance testing and add five screenshot groups
- [ ] Add cross-account isolation and conversation regression tests against the integrated backend
- [ ] Measure actual response latency and evaluate supported workflow coverage
- [ ] Explore optional low-cost hybrid routing and on-demand evaluation

Public application deployment is outside the scope of this local-only release.

---

## Example Endpoints

These are historical course examples, not defaults. Set only endpoints and models you are authorized to use in `.env`.

### LLM

- **URL**: `<authorized-llm-base-url>`
- **Model**: `qwen3-30b-a3b-fp8` (reasoning enabled)
- **API**: OpenAI-compatible chat completions (`/v1/chat/completions`)
- **Reasoning**: The model produces `<think>...</think>` blocks which are stripped by `llm_client.py`

### Embedding

- **URL**: `<authorized-embedding-base-url>`
- **Model**: `all-MiniLM-L6-v2`
- **API**: OpenAI-compatible embeddings (`/v1/embeddings`)
- **Output**: 384-dimensional vectors

---

## Credits & License

Original Group 17 project for RSM8430H, University of Toronto, Rotman School of Management: Samir Hendawi · Yuyan Zhang · Jiaer Jiang · Ce Shen · Junyan Yue.

Portfolio refactoring: Ce Shen. Original team contributions are retained and acknowledged. This independent educational prototype is not affiliated with or endorsed by Uber Eats. No open-source license or permission to redistribute third-party content is asserted here. Confirm team authorization and applicable data/content usage rights before making the repository public.
