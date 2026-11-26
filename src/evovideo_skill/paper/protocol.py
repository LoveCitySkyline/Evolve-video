"""Dependency pricing and S/F/U accounting, without model or network access."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from typing import Any


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def fingerprint(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject(value):
        raise ValueError(f"Non-finite JSON number: {value}")

    with open(path, encoding="utf-8") as stream:
        return json.load(stream, object_pairs_hook=unique, parse_constant=reject)


def price_graph(nodes, targets, cache_fingerprints=()):
    """Price the exact dependency closure; an ID alone never establishes reuse.

    Node specifications bind model, seed, prompts and input artifact digests in
    ``parameters``. Parent identities recursively enter each request identity.
    Thus changing an upstream input invalidates downstream cached requests.
    This is planning arithmetic, not an execution or billing receipt.
    """
    by_id = {}
    for node in nodes:
        if not isinstance(node, dict) or set(node) != {
                "id", "kind", "dependencies", "parameters", "seconds"}:
            raise ValueError("Each node needs exactly id/kind/dependencies/parameters/seconds")
        ident = node["id"]
        if not isinstance(ident, str) or not ident or ident in by_id:
            raise ValueError("Node IDs must be nonempty and unique")
        if node["kind"] not in {"generate", "extract", "compose"}:
            raise ValueError("Unsupported node kind")
        deps = node["dependencies"]
        if (not isinstance(deps, list) or any(not isinstance(x, str) for x in deps)
                or len(deps) != len(set(deps))):
            raise ValueError("Dependencies must be distinct node IDs")
        seconds = node["seconds"]
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Seconds must be finite and nonnegative")
        if (node["kind"] == "generate") != (seconds > 0):
            raise ValueError("Only generation nodes have positive requested video seconds")
        if not isinstance(node["parameters"], dict):
            raise ValueError("Explicit parameter bindings required")
        by_id[ident] = node
    if not targets or len(targets) != len(set(targets)):
        raise ValueError("At least one distinct target is required")
    cache = set(cache_fingerprints)
    if any(not isinstance(h, str) or len(h) != 64 or
           any(c not in "0123456789abcdef" for c in h) for h in cache):
        raise ValueError("Cache identities must be lowercase SHA256 fingerprints")
    identities, visiting = {}, set()

    def identity(ident):
        if ident not in by_id:
            raise ValueError(f"Missing dependency: {ident}")
        if ident in visiting:
            raise ValueError("Conditioning graph contains a cycle")
        if ident not in identities:
            visiting.add(ident)
            node = by_id[ident]
            parent_ids = [identity(parent) for parent in node["dependencies"]]
            identities[ident] = fingerprint({"node": node, "parents": parent_ids})
            visiting.remove(ident)
        return identities[ident]

    # Validate even unreachable components, rather than hiding a broken graph.
    for ident in by_id:
        identity(ident)
    needed = set()

    def require_node(ident):
        if ident not in by_id:
            raise ValueError(f"Missing target: {ident}")
        if identities[ident] in cache or ident in needed:
            return
        needed.add(ident)
        for parent in by_id[ident]["dependencies"]:
            require_node(parent)

    for target in targets:
        require_node(target)
    generated = [by_id[ident] for ident in sorted(needed)
                 if by_id[ident]["kind"] == "generate"]
    return {"schema": "evolvevideo-closure-price-v1", "required_nodes": sorted(needed),
            "generation_calls": len(generated),
            "requested_video_seconds": sum(n["seconds"] for n in generated),
            "fingerprints": identities, "executed": False}


def requirement_summary(requirement_ids, labels):
    """Missing labels remain U; any explicit F makes complete success F."""
    if (not requirement_ids or len(requirement_ids) != len(set(requirement_ids))
            or any(not isinstance(x, str) or not x for x in requirement_ids)):
        raise ValueError("Nonempty distinct declared requirements required")
    if not isinstance(labels, dict) or set(labels) - set(requirement_ids):
        raise ValueError("Judgments must refer only to declared requirements")
    if any(value not in ("S", "F", "U") for value in labels.values()):
        raise ValueError("Only explicit S/F/U judgments are accepted")
    counts = Counter(labels.get(ident, "U") for ident in requirement_ids)
    total = len(requirement_ids)
    status = "F" if counts["F"] else "S" if counts["S"] == total else "U"
    return {"status": status, "counts": {k: counts[k] for k in ("S", "F", "U")},
            "support_lower": counts["S"] / total,
            "support_upper": (counts["S"] + counts["U"]) / total,
            "missing_labels": total - len(labels)}


def summarize_cohort(cohort, judgments):
    """Equal-story support with every predeclared case retained, including missing."""
    if not isinstance(cohort, dict) or not cohort:
        raise ValueError("Predeclared nonempty cohort required")
    if not isinstance(judgments, dict) or set(judgments) - set(cohort):
        raise ValueError("Unexpected judgment cases")
    rows = {ident: requirement_summary(reqs, judgments.get(ident, {}))
            for ident, reqs in cohort.items()}
    counts = Counter(row["status"] for row in rows.values())
    return {"schema": "evolvevideo-tristate-summary-v1", "N": len(rows),
            "strict": {k: counts[k] for k in ("S", "F", "U")},
            "case_mean_support_lower": sum(r["support_lower"] for r in rows.values()) / len(rows),
            "case_mean_support_upper": sum(r["support_upper"] for r in rows.values()) / len(rows),
            "cases": rows, "new_visual_judgments": 0}
