"""Central pipeline configuration. Defaults come from the hyperparams file
(clustering) and the extraction planner's V5_DEFAULT. Models/keys come from the
environment (.env), shared by both stages so embeddings live in one space."""

from __future__ import annotations

import os
from pathlib import Path

from ..extraction.lib.config import build_client as _build_proxy_client, load_config

PIPELINE_ROOT = Path(__file__).resolve().parent.parent
HYPERPARAMS_PATH = PIPELINE_ROOT / "clustering_stage" / "hyperparams.json"

# Which clustering run feeds extraction (algo/variant produced by the clustering stage).
DEFAULT_RUN_REL = "clustering/hdbscan/mcs5_ms3.json"

# Chat model for fact-gen (generate_facts) -- slow/high-quality.
CHAT_MODEL = os.environ.get("PIPELINE_CHAT_MODEL", "gpt-5.2")
# Chat model for query-gen (design_cards / design_cards_with_template) -- fast/cheap,
# also used to pick each card's background design.
QUERY_MODEL = os.environ.get("PIPELINE_QUERY_MODEL", "gpt-4.1-nano")
# Embedding model — MUST match the clustering stage's OPENAI_EMBEDDING_MODEL so the
# chunk embeddings (from embeddings.npz) and the query embeddings share one space.
EMBED_MODEL = os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large")


def build_client():
    """Proxy-aware OpenAI client (same convention as the clustering stage)."""
    return _build_proxy_client(load_config())


def apply_to_planner(planner_module) -> None:
    """Point the extraction planner at the configured chat/embedding models."""
    planner_module.CHAT_MODEL = CHAT_MODEL
    planner_module.EMBED_MODEL = EMBED_MODEL
