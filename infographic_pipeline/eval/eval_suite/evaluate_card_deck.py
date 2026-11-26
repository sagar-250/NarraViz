#!/usr/bin/env python3
"""Evaluate a rendered card deck against its planner spec.

Usage:
    python evaluate_card_deck.py <card_deck_dir> <layout_json> [--model MODEL] [--out OUT.json]

Example:
    python evaluate_card_deck.py \\
        runs/mydoc/design_combined \\
        runs/mydoc/design_combined/layout_design_combined.json

Builds a CardDeck from <card_deck_dir> (rendered card_NN.png images) and
<layout_json> (the sibling planner spec with a "sections" list), then runs,
in parallel, the LLM-judged card_deck_eval suite (prompt adherence, visual
consistency, BizGen holistic judge) and the bbox-based suite (geometry,
density, readability, flow, rendering, groups -- generating each card's
boxes JSON via a VLM grounding pass if one doesn't already exist next to the
image), merging both into one extensive report.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

from card_deck_eval.bbox_eval import run_bbox_eval_suite
from card_deck_eval.loader import build_card_deck
from card_deck_eval.suite import CardDeckEvalSuite
from infographic_eval.llm_client import _ENDPOINT, load_api_key

_DEFAULT_MODEL = 'gpt-4.1'


def evaluate_card_deck(
    images_dir: str,
    layout_json_path: str,
    model: str = _DEFAULT_MODEL,
    card_workers: int = 4,
    force_detect: bool = False,
) -> dict:
    """Build a CardDeck from disk and run the full eval suite against it.

    Runs two independent suites in parallel and merges their results:
    - the LLM-judged card_deck_eval suite (prompt_adherence, visual_consistency,
      bizgen), scored off the planner spec + rendered images.
    - the bbox-based suite (geometry, density, readability, flow, rendering,
      groups) per card, keyed under "bbox_eval" -- boxes JSON is generated via
      a VLM grounding pass on demand (cached next to each image) if it doesn't
      already exist.
    """
    deck = build_card_deck(images_dir, layout_json_path)
    client = OpenAI(base_url=_ENDPOINT, api_key='Bearer ' + load_api_key())
    suite = CardDeckEvalSuite(deck=deck, client=client, model=model, card_workers=card_workers)

    with ThreadPoolExecutor(max_workers=2) as ex:
        suite_future = ex.submit(suite.run)
        bbox_future = ex.submit(run_bbox_eval_suite, deck, force_detect, card_workers)
        results = suite_future.result()
        results['bbox_eval'] = bbox_future.result()

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images_dir', help='Directory of rendered card_NN.png images')
    parser.add_argument('layout_json', help='Sibling layout_design_*.json planner spec')
    parser.add_argument('--model', default=_DEFAULT_MODEL, help=f'Vision model (default: {_DEFAULT_MODEL})')
    parser.add_argument('--card-workers', type=int, default=4, help='Per-evaluator card parallelism (default: 4)')
    parser.add_argument(
        '--force-detect',
        action='store_true',
        help='Re-run VLM box detection even if a card_NN_boxes.json already exists next to the image',
    )
    parser.add_argument('--out', help='Write JSON result to this path instead of stdout')
    args = parser.parse_args()

    result = evaluate_card_deck(
        args.images_dir,
        args.layout_json,
        model=args.model,
        card_workers=args.card_workers,
        force_detect=args.force_detect,
    )

    output = json.dumps(result, indent=2)
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            f.write(output)
        print(f'Wrote result to {args.out}')
    else:
        print(output)


if __name__ == '__main__':
    sys.exit(main())
