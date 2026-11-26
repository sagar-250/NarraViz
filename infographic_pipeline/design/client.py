"""Adapter exposing the `.chat_json(user, system, max_tokens)` interface that
layout_designer expects, on top of the proxy OpenAI-compatible client. Uses the
tolerant JSON parser so a stray control char in a long layout reply doesn't crash
a card (it falls back to that card's minimal section instead)."""

from __future__ import annotations

from ..extraction.planner import parse_json


class ChatJSONClient:
    def __init__(self, client, model: str, session_id: str = "layout"):
        self.client = client
        self.model = model
        self.session_id = session_id

    def chat_json(self, user: str, system: str, max_tokens: int | None = None) -> dict:
        kw = dict(
            model=self.model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            extra_body={"tags": [{"key": "session_id", "value": self.session_id},
                                 {"key": "pipeline", "value": "layout-design"}]},
        )
        try:
            resp = self.client.chat.completions.create(**kw, max_tokens=max_tokens) \
                if max_tokens else self.client.chat.completions.create(**kw)
        except Exception:
            resp = self.client.chat.completions.create(**kw)   # provider rejected max_tokens
        return parse_json(resp.choices[0].message.content or "") or {}
