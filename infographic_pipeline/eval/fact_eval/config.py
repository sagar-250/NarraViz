"""API config for fact_eval.

Reuses the same proxy .env convention as baselines/clustering (OPENAI_API_KEY,
OPENAI_ENDPOINT) but pins the embedding model to text-embedding-3-small by
default — independent of whatever OPENAI_EMBEDDING_MODEL the clustering pipeline
uses — so this stage always embeds with the model we asked for.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

DEFAULT_EMBED_MODEL = "text-embedding-3-small"


@dataclass
class ApiConfig:
    api_key: str
    endpoint: str
    embedding_model: str


def load_config(
    explicit_env: Path | None = None, embedding_model: str | None = None
) -> ApiConfig:
    """Find a .env (explicit → cwd/parents → repo baselines/.env), load API creds."""
    pkg_root = Path(__file__).resolve().parent
    candidates: list[Path] = []
    if explicit_env is not None:
        candidates.append(explicit_env)
    candidates.extend(d / ".env" for d in [Path.cwd(), *Path.cwd().parents])
    candidates.append(pkg_root / ".env")
    candidates.append(pkg_root.parent / "baselines" / ".env")

    seen: set[Path] = set()
    for env_path in candidates:
        resolved = env_path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.exists():
            load_dotenv(resolved)
            print(f"[init] loaded env from {resolved}")
            break

    api_key = os.environ.get("OPENAI_API_KEY")
    endpoint = os.environ.get("OPENAI_ENDPOINT")
    missing = [n for n, v in (("OPENAI_API_KEY", api_key), ("OPENAI_ENDPOINT", endpoint)) if not v]
    if missing:
        searched = "\n  ".join(str(p) for p in seen)
        sys.exit(
            "Missing required env vars: " + ", ".join(missing) + ".\n"
            "Searched for .env at:\n  " + searched
        )
    return ApiConfig(
        api_key=api_key,
        endpoint=endpoint,
        embedding_model=embedding_model or DEFAULT_EMBED_MODEL,
    )


def make_client(cfg: ApiConfig) -> OpenAI:
    return OpenAI(
        api_key="Bearer " + cfg.api_key,
        base_url=cfg.endpoint,
        timeout=90.0,
        max_retries=0,
    )
