"""Run the metrics currently in scope -- geometry (overlap/clipping/alignment/
balance), density, readability, flow, groups -- against one card and print/save a report.

hierarchy/semantics/fidelity are deliberately not wired in yet; add them once
those modules exist and are back in scope.

Usage: python3 evaluate_card.py <boxes.json> <image_path> [--out report.json]
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from PIL import Image

from infographic_eval.density import analyze_density
from infographic_eval.flow import analyze_flow, build_flow_boxes, compute_excluded_indices
from infographic_eval.flow_viz import render_flow_sequences
from infographic_eval.geometry import analyze_geometry
from infographic_eval.llm_client import LLMClient
from infographic_eval.parse import empty_content_violations, load_boxes
from infographic_eval.readability import analyze_readability
from infographic_eval.rendering import analyze_rendering


def evaluate(boxes_path: Path, image_path: Path, render_flags_path: Path | None = None) -> dict:
    image = Image.open(image_path)
    width, height = image.size
    boxes = load_boxes(boxes_path, image)

    llm_client = LLMClient()
    excluded = compute_excluded_indices(boxes, image_path, llm_client)

    geometry = analyze_geometry(boxes, width, height)
    density = analyze_density(boxes, width, height, excluded)
    readability = analyze_readability(boxes, excluded=excluded)
    flow_boxes = build_flow_boxes(boxes, excluded)
    flow, groups = analyze_flow(flow_boxes, width, height, llm_client, excluded=excluded)
    rendering = analyze_rendering(boxes, image)

    if render_flags_path is not None:
        saved = render_flow_sequences(image, flow_boxes, flow, render_flags_path)
        if saved:
            for p in saved:
                print(f"wrote flow-sequence overlay to {p}")
        else:
            print("no flagged transitions -- nothing to render")

    return {
        "card_id": boxes_path.stem.removesuffix("_boxes"),
        "num_boxes": len(boxes),
        "empty_content_violations": empty_content_violations(boxes),
        "geometry": asdict(geometry),
        "density": asdict(density),
        "readability": asdict(readability),
        "flow": asdict(flow),
        "groups": asdict(groups),
        "rendering": asdict(rendering),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("boxes_json")
    ap.add_argument("image_path")
    ap.add_argument("--out", help="write JSON report here (default: <stem>_report.json next to boxes_json)")
    ap.add_argument(
        "--render-flags",
        help="path to save a flow-sequence overlay PNG per flagged flow: every box in the flow "
        "gets a numbered badge showing its visit order, hops are drawn as a bowed path (green="
        "agrees with geometry, red=flagged), and flagged hops get a dotted line to the box they "
        "skipped past. Multiple flagged flows get suffixed filenames.",
    )
    args = ap.parse_args()

    boxes_path = Path(args.boxes_json)
    render_flags_path = Path(args.render_flags) if args.render_flags else None
    report = evaluate(boxes_path, Path(args.image_path), render_flags_path)

    out_path = Path(args.out) if args.out else boxes_path.parent / f"{report['card_id']}_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
