#!/usr/bin/env python3
"""Replay archived C-conditioned results without generation or new judgment."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from evovideo_skill.paper.frozen_aggregate import summarize
from evovideo_skill.paper.protocol import read_json

ROOT = Path(__file__).resolve().parents[1]


def verify_artifacts():
    manifest = read_json(ROOT / "paper/artifact-provenance.json")
    for item in manifest["artifacts"]:
        path = ROOT / item["release_file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["release_sha256"]:
            raise ValueError(f"Released artifact changed: {item['release_file']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.error("Output directory exists; preserve it and choose a new path")
    verify_artifacts()
    base = read_json(ROOT / "paper/results/fixed_endpoints.json")
    rows = []
    for split, expected_n, expected_story in [("validation", 50, 25), ("test", 150, 65)]:
        result = read_json(ROOT / f"paper/results/{split}.json")
        for phase, phase_key in [("raw", "source_RAW"), ("admitted", "independently_admitted")]:
            archived = result[phase_key]
            selected = [r["raw_selected_baseline_endpoint"] for r in archived["rows"]]
            if len(selected) != expected_n or len({r["id"] for r in selected}) != expected_n:
                raise ValueError("Original cohort is incomplete or duplicated")
            endpoints = {"selected": selected}
            for route in ("D", "G", "C", "CG"):
                endpoints["fixed_" + route] = [r for r in base["route_reports"][route]["cases"]
                                                if r["split"] == split]
            for method, cases in endpoints.items():
                for scope in ("all", "story"):
                    subset = cases if scope == "all" else [r for r in cases if r["variant"] == "expanded_story"]
                    if len(subset) != (expected_n if scope == "all" else expected_story):
                        raise ValueError("Changed declared denominator")
                    actual = summarize(subset)
                    expected = archived["methods"][method][scope]
                    # These are the original rational formulas applied to original counts.
                    if actual != expected:
                        raise ValueError(f"Archived table mismatch: {split}/{phase}/{method}/{scope}")
                    rows.append({"split": split, "phase": phase, "scope": scope,
                                 "method": method, "N": actual["N"], **actual["strict"],
                                 "support_lower": actual["all_criteria_case_mean"]["lower"],
                                 "support_upper": actual["all_criteria_case_mean"]["upper"]})
    args.output_dir.mkdir(parents=True)
    with (args.output_dir / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    record = {"status": "PASS_ARCHIVED_ENDPOINT_REPLAY", "rows_verified": len(rows),
              "generation_calls": 0, "new_visual_judgments": 0,
              "scope": "C-conditioned existing C/CG bank, retrospectively exposed heldout",
              "seed": 42, "four_terminal_test_stories_retained": True,
              "TRAIN48_independent_admission": "not_measured"}
    (args.output_dir / "verification.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__": raise SystemExit(main())
