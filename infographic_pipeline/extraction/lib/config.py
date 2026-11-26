"""Configuration & client construction for the GT-extraction pipeline.

All models (the 5-model judging panel, the single-call summarizer, and the
final adjudicator) talk to the SAME proxy endpoint with the SAME key — only
the ``model`` string differs. Env is loaded from, in priority order:

  1. an explicit ``--env-file`` path
  2. ``gt_extraction/.env.gt``
  3. the project-root ``.env`` (shared with the clustering pipeline)

so the endpoint/key already present in the clustering ``.env`` are reused while
the GT-specific model ids can be overridden in ``.env.gt``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

PKG_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PKG_DIR.parent


# friendly panel name -> env var holding the proxy model id
PANEL_ENV = {
    "gpt-5.2":          "GT_MODEL_GPT",
    "claude-opus-4.6":  "GT_MODEL_CLAUDE",
    "gemini-3.1-pro":   "GT_MODEL_GEMINI",
    "qwen-3.5-397b":    "GT_MODEL_QWEN",
    "llama-3.3-70b":    "GT_MODEL_LLAMA",
}

# fallback proxy model ids if the env vars are not set (so a dry-run works and
# so the pipeline is runnable once the proxy actually serves these names)
PANEL_DEFAULTS = {
    "GT_MODEL_GPT":    "gpt-5.2",
    "GT_MODEL_CLAUDE": "claude-opus-4.6",
    "GT_MODEL_GEMINI": "gemini-3.1-pro-preview",
    "GT_MODEL_QWEN":   "qwen-3.5-397b-a17b-FP8",
    "GT_MODEL_LLAMA":  "llama-3-3-70b",
}


@dataclass
class Config:
    api_key: str
    endpoint: str
    summary_model: str            # cluster summaries + set theme (single-call stage)
    judge_model: str              # final adjudicator
    panel: dict[str, str]         # friendly name -> proxy model id (insertion order = panel order)
    max_workers: int = 16
    selection_threshold: int = 3  # derived include if final score >= threshold

    @property
    def panel_names(self) -> list[str]:
        return list(self.panel.keys())


def _strip(v: str | None) -> str | None:
    if v is None:
        return None
    v = v.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
        v = v[1:-1].strip()
    return v


def load_config(explicit_env: Path | None = None) -> Config:
    # Merge sources by priority (highest first). Blank values are ignored so the
    # empty placeholders in .env.gt fall through to the project .env / os.environ.
    merged: dict[str, str] = {}
    # Search the pipeline dir and every ancestor for .env / .env.gt so credentials
    # can live at the repo root (self-contained pipeline, shared with clustering).
    sources = [explicit_env]
    for d in [PKG_DIR, *PKG_DIR.parents]:
        sources += [d / ".env.gt", d / ".env"]
    for path in sources:
        if path and Path(path).exists():
            for k, v in dotenv_values(path).items():
                sv = _strip(v)
                if sv and k not in merged:        # earlier source wins
                    merged[k] = sv
    # os.environ has lowest priority (so explicit shell exports still work)
    def get(key: str) -> str | None:
        return merged.get(key) or _strip(os.environ.get(key))

    api_key  = get("OPENAI_API_KEY")
    endpoint = get("OPENAI_ENDPOINT")
    if not api_key or not endpoint:
        raise SystemExit(
            "OPENAI_API_KEY / OPENAI_ENDPOINT not found. Fill gt_extraction/.env.gt "
            "or the project .env before running (use --dry-run to test offline)."
        )

    summary_model = get("GT_SUMMARY_MODEL") or "gpt-4.1"
    judge_model   = get("GT_JUDGE_MODEL")   or "gpt-5.2"

    panel = {}
    for name, env_var in PANEL_ENV.items():
        panel[name] = get(env_var) or PANEL_DEFAULTS[env_var]

    max_workers = int(get("GT_MAX_WORKERS") or "16")

    return Config(
        api_key=api_key,
        endpoint=endpoint,
        summary_model=summary_model,
        judge_model=judge_model,
        panel=panel,
        max_workers=max_workers,
    )


def build_client(cfg: Config):
    """Proxy-aware OpenAI client (matches the clustering pipeline convention)."""
    from openai import OpenAI

    return OpenAI(
        api_key="Bearer " + cfg.api_key,
        base_url=cfg.endpoint,
        timeout=120.0,
        max_retries=4,
    )
