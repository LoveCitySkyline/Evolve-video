"""Offline release CLI. No command in this module submits a model request."""
from __future__ import annotations

import argparse
import json
import platform
import shutil

from .protocol import price_graph, read_json, summarize_cohort


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="Print dependency availability without installing anything")
    p = sub.add_parser("price", help="Price a graph without executing it")
    p.add_argument("graph", help="JSON with nodes, targets, optional cache_fingerprints")
    p = sub.add_parser("score", help="Summarize supplied S/F/U labels, preserving the cohort")
    p.add_argument("labels", help="JSON with cohort and judgments")
    args = parser.parse_args(argv)
    if args.command == "doctor":
        result = {"python": platform.python_version(),
                  "ffmpeg": shutil.which("ffmpeg"), "ffprobe": shutil.which("ffprobe"),
                  "network_required": False, "generation_calls": 0}
    elif args.command == "price":
        doc = read_json(args.graph)
        result = price_graph(doc["nodes"], doc["targets"], doc.get("cache_fingerprints", []))
    else:
        doc = read_json(args.labels)
        result = summarize_cohort(doc["cohort"], doc["judgments"])
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
