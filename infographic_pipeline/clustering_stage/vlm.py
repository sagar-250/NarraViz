"""Replace markdown image blocks with detailed VLM descriptions.

Input MD pattern:

    ![](images/<hash>.jpg)

    <details>
    <summary>natural_image</summary>

    short caption
    </details>

The <details> caption is ignored; the actual image file is sent to the VLM
to produce a detailed description, and the entire image+details block is
replaced inline with:

    [Image: <detailed description>]
"""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential

DEFAULT_MAX_WORKERS = 8
VLM_PROMPT = (
    "Describe this image in detail for a downstream text retrieval system. "
    "Cover: subject(s), setting, notable objects, spatial layout, colors, "
    "text/symbols if any, and overall mood. Be specific and factual; do not "
    "speculate. 3-6 sentences."
)

_IMG_BLOCK_RE = re.compile(
    r"!\[[^\]]*\]\((?P<path>[^)]+)\)"
    r"(?:\s*<details>.*?</details>)?",
    re.DOTALL,
)


def _encode_image(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    if not mime:
        mime = "image/jpeg"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


@retry(
    wait=wait_random_exponential(multiplier=1, max=120),
    stop=stop_after_attempt(10),
    reraise=True,
)
def _describe_image(client: OpenAI, path: Path, model: str, session_id: str) -> str:
    data_url = _encode_image(path)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": VLM_PROMPT},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        max_tokens=400,
        extra_body={
            "metadata": {
                "tags": [
                    "is_multimodal:true",
                    "task_name:vlm_image_description",
                    f"session_id:{session_id}",
                ],
            }
        },
    )
    return resp.choices[0].message.content.strip()


def process_markdown(
    md_path: Path,
    out_path: Path,
    client: OpenAI,
    model: str,
    session_id: str,
    cache_path: Path | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> Path:
    """Replace image blocks in md_path with VLM descriptions; write to out_path.

    VLM calls are dispatched concurrently with up to `max_workers` threads.
    A description cache (keyed by image-file sha256) avoids repeated API calls
    across runs. Each new cache entry is flushed to disk under a lock so an
    interrupted run still saves progress.
    """
    md = md_path.read_text(encoding="utf-8")
    md_dir = md_path.parent

    cache: dict[str, str] = {}
    if cache_path and cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    # Pass 1: walk all image blocks, build path → sha256 and pending set.
    path_to_key: dict[Path, str | None] = {}
    pending: dict[str, Path] = {}
    for match in _IMG_BLOCK_RE.finditer(md):
        rel = match.group("path").strip()
        img_path = (md_dir / rel).resolve()
        if not img_path.exists():
            path_to_key[img_path] = None
            continue
        if img_path in path_to_key:
            continue
        key = hashlib.sha256(img_path.read_bytes()).hexdigest()
        path_to_key[img_path] = key
        if key not in cache and key not in pending:
            pending[key] = img_path

    # Pass 2: describe pending images concurrently.
    cache_lock = threading.Lock()

    def _fetch(item: tuple[str, Path]) -> None:
        key, img_path = item
        desc = _describe_image(client, img_path, model, session_id)
        with cache_lock:
            cache[key] = desc
            if cache_path:
                cache_path.write_text(
                    json.dumps(cache, indent=2), encoding="utf-8"
                )

    n_blocks   = len(path_to_key)
    n_missing  = sum(1 for v in path_to_key.values() if v is None)
    n_cached   = n_blocks - n_missing - len(pending)
    if not path_to_key:
        print("[vlm] no image blocks found in markdown — skipping VLM calls")
    elif not pending:
        msg = f"[vlm] {n_blocks} image block(s): {n_cached} cached, {n_missing} file(s) not found — no new API calls"
        print(msg)
    else:
        print(
            f"[vlm] {n_blocks} image block(s): {len(pending)} new, "
            f"{n_cached} cached, {n_missing} file(s) not found — "
            f"describing {len(pending)} with up to {max_workers} concurrent requests"
        )
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            list(ex.map(_fetch, pending.items()))

    # Pass 3: substitute using the fully-populated cache.
    def _replace(match: re.Match) -> str:
        rel = match.group("path").strip()
        img_path = (md_dir / rel).resolve()
        key = path_to_key.get(img_path)
        if key is None:
            return f"[Image: (file not found: {rel})]"
        return f"[Image: {cache[key]}]"

    new_md = _IMG_BLOCK_RE.sub(_replace, md)
    out_path.write_text(new_md, encoding="utf-8")
    return out_path
