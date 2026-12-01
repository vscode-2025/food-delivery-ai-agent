"""Configuration for the local food delivery support demo."""

import ipaddress
import os
from urllib.parse import urlsplit

from dotenv import load_dotenv

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"), override=False)

# ── LLM Endpoint ──────────────────────────────────────────────────────
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")

# ── Embedding ─────────────────────────────────────────────────────────
EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL", "")
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "")

APP_MODE = os.getenv("APP_MODE", "").strip().lower()
DEMO_MODE = APP_MODE == "demo"
DEMO_PASSWORD = os.getenv("DEMO_PASSWORD", "")
OFFLINE_DEMO = os.getenv("OFFLINE_DEMO", "").strip().lower() == "true"

def require_demo_mode():
    if not DEMO_MODE:
        raise RuntimeError("Demo mode is disabled. Set APP_MODE=demo for local demonstration only.")

def require_configured(value: str, name: str):
    if not value.strip():
        raise RuntimeError(f"{name} must be configured in the environment.")

def validate_api_url(value: str, name: str):
    require_configured(value, name)
    if any(c.isspace() for c in value):
        raise ValueError(f"{name} must be a valid HTTPS URL or a loopback HTTP URL.")
    try:
        url = urlsplit(value)
        hostname = url.hostname
        port = url.port
    except ValueError as exc:
        raise ValueError(f"{name} must be a valid HTTPS URL or a loopback HTTP URL.") from exc
    if not hostname or url.username is not None or url.password is not None or url.query or url.fragment:
        raise ValueError(f"{name} must not contain credentials, a query, or a fragment.")
    if port == 0:
        raise ValueError(f"{name} must have a valid port.")
    try:
        loopback = ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        loopback = hostname.lower() == "localhost"
    if url.scheme != "https" and not (url.scheme == "http" and loopback):
        raise ValueError(f"{name} must use HTTPS, unless it points to loopback.")

# ── RAG ───────────────────────────────────────────────────────────────
CHUNK_SIZE = 400
CHUNK_OVERLAP = 80
TOP_K = 5

# ── Paths ─────────────────────────────────────────────────────────────
# Knowledge base (read-only, from repo)
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
KNOWLEDGE_FILE = os.path.join(DATA_DIR, "knowledge_base.json")

# Writable storage: use /tmp on Streamlit Cloud, data/ locally
_on_cloud = os.path.exists("/mount/src")
WRITABLE_DIR = "/tmp/uber_eats_agent_demo" if _on_cloud else os.path.join(DATA_DIR, "demo")
os.makedirs(WRITABLE_DIR, exist_ok=True)

MEMORY_DB = os.path.join(WRITABLE_DIR, "memory.db")
ORDERS_DB = os.path.join(WRITABLE_DIR, "orders.db")
TICKETS_DB = os.path.join(WRITABLE_DIR, "tickets.db")
VECTORSTORE_CACHE = os.path.join(WRITABLE_DIR, "vectorstore.pkl")