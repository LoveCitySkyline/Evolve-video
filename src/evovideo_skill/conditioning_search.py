"""Task-scoped signed interaction graphs and bounded active factorial selection.

The estimator is an empirical, task-balanced table, not a trained quality model.
Only measured train interventions update it. Unseen pairs retain prior uncertainty.
"""
from copy import deepcopy
from itertools import combinations
import math
import re
import random
import statistics

from evovideo_skill.conditioning_interactions import condition_only, changes, merge_factors
from evovideo_skill.conditioning_memory import metric_vector, task_state, validate_strategy
from evovideo_skill.conditioning_repair import check_local_candidate
from evovideo_skill.graph_skill import ToolPathGraph
from evovideo_skill.research_protocol import decode_graph, graph_payload, generation_credits, validate_candidate
from evovideo_skill.research_subgraphs import stable_hash
from evovideo_skill.conditioning_cost import cost_options, profile, penalty, delta
from evovideo_skill import conditioning_evidence as dimensional


DEFAULTS = {
    "enabled": False, "pool_size": 4, "exploration_beta": .5, "prior_std": .1,
    "min_uncertainty": .01, "local_repair": True, "max_separator_size": 3,
    "max_separator_candidates": 2000, "boundary_limit": 4,
    "preservation_threshold": .85, "preservation_tolerance": .03,
    "selection": "empirical", "structural_backoff": True, "backoff_min_tasks": 2,
}


def search_options(config):
    raw = config.get("active_graph_search", {})
    if not isinstance(raw, dict) or set(raw) - DEFAULTS.keys():
        raise ValueError("invalid active_graph_search settings")
    options = {**DEFAULTS, **raw}
    if options["selection"] not in {"empirical", "random"}:
        raise ValueError("selection must be empirical or random")
    if type(options["backoff_min_tasks"]) is not int or options["backoff_min_tasks"] < 2:
        raise ValueError("backoff_min_tasks must be at least two independent tasks")
    for key in ("enabled", "local_repair", "structural_backoff"):
        if type(options[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    for key, low, high in (("pool_size", 2, 8), ("max_separator_size", 1, 4),
                           ("max_separator_candidates", 1, 10000), ("boundary_limit", 1, 16)):
        if type(options[key]) is not int or not low <= options[key] <= high:
            raise ValueError(f"{key} must be in [{low}, {high}]")
    for key in ("exploration_beta", "prior_std", "min_uncertainty",
                "preservation_threshold", "preservation_tolerance"):
        if type(options[key]) not in (int, float) or not math.isfinite(options[key]) or options[key] < 0:
            raise ValueError(f"invalid {key}")
    if not 0 < options["min_uncertainty"] <= options["prior_std"] <= 1:
        raise ValueError("require 0 < min_uncertainty <= prior_std <= 1")
    if options["preservation_threshold"] > 1 or options["preservation_tolerance"] > 1:
        raise ValueError("preservation settings must be in [0,1]")
    if options["enabled"] and config["search_mode"] != "factorial":
        raise ValueError("active graph search requires search_mode=factorial")
    return options


def context_view(task, records):
    state = task_state(task)
    return {k: deepcopy(state[k]) for k in ("family", "mode", "requires_audio", "duration_seconds",
                                           "shot_count", "reference_counts")} | {
        "criteria": sorted(metric_vector(records[0])) if records else [],
        "failed_criteria": sorted({name for r in records for segment in r.get("feedback", {}).get("failed_segments", [])
                                   if isinstance(segment, dict) for name in segment.get("failed_criteria", []) if isinstance(name, str)}),
        "shot_durations": [s.get("duration_seconds") for s in task.metadata.get("h3_shots", [])]}


def graph_sketch(task, graph):
    """Conservative node-order normalization; no claim of general isomorphism."""
    ids = {n.node_id: f"n{i}" for i, n in enumerate(graph.nodes)}
    refs = {r.get("id"): f"reference:{i}:{r.get('kind')}:{r.get('role')}:{r.get('semantic_role')}"
            for i, r in enumerate(task.metadata.get("h3_references", []))}
    refs.setdefault("source-video", "source-video" if task.reference_video else "unavailable-source-video")

    def clean(value, key=""):
        if key == "prompt":
            return "$fixed_task_prompt"
        if key in {"reference_id", "reference_ids"}:
            if isinstance(value, list):
                return [clean(v, "reference_id") for v in value]
            return refs.get(value, "unknown_reference:" + stable_hash(value)[:12])
        if key in {"source", "source_node", "source_nodes"}:
            if isinstance(value, list):
                return [clean(v, "source") for v in value]
            return ids.get(value, "unknown_source:" + stable_hash(value)[:12])
        if isinstance(value, dict):
            return {k: clean(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v, key) for v in value]
        if isinstance(value, str) and ("/" in value or task.task_id in value):
            return "opaque:" + stable_hash(value)[:12]
        return value
    return {"nodes": [{"node_id": ids[n.node_id], "tool": n.name, "type": n.node_type,
                        "config": clean(n.config)} for n in graph.nodes],
            "edges": [{"source": ids[e.source], "target": ids[e.target],
                       "condition": e.condition, "config": clean(e.config)} for e in graph.edges]}


def factor_descriptor(task, anchor, graph, context):
    # Both endpoints are retained: the same field edit on a different scaffold is
    # a different intervention, even if the planner reuses the same strategy name.
    value = {"context": context, "before": graph_sketch(task, anchor), "after": graph_sketch(task, graph)}
    from evovideo_skill.strategy_contracts import structural_template
    scope = {k: deepcopy(v) for k, v in context.items() if k not in {"duration_seconds", "shot_durations"}}
    transfer = {"scope": scope, "before": structural_template(anchor), "after": structural_template(graph)}
    return {"factor_id": stable_hash(value)[:24], "transfer_id": stable_hash(transfer)[:24], **value}


class SignedInteractionGraph:
    def __init__(self, data=None):
        self.data = deepcopy(data or {"version": "signed-conditioning-v1", "nodes": {}, "edges": {}})

    def observe(self, task, descriptors, interaction, event_id):
        if not event_id.startswith("factorial/"):
            raise ValueError("signed evidence can only be updated by training factorials")
        for label in ("a", "b"):
            descriptor = descriptors[label]
            node = self.data["nodes"].setdefault(descriptor["factor_id"], {**descriptor, "observations": {}})
            effect = interaction["marginal_effects"][label]
            node["observations"].setdefault(event_id, {"task_id": task.task_id,
                "values": [p["delta"] for p in effect["pairs"]], "metrics": effect["metric_deltas"],
                "cost_effect": deepcopy(effect.get("cost_effect"))})
        keys = sorted(descriptors[k]["factor_id"] for k in ("a", "b"))
        edge_id = stable_hash(keys)[:24]
        edge = self.data["edges"].setdefault(edge_id, {"factors": keys,
            "transfer_factors": sorted(d.get("transfer_id", d["factor_id"]) for d in descriptors.values()), "observations": {}})
        edge["observations"].setdefault(event_id, {"task_id": task.task_id,
            "values": [p["interaction"] for p in interaction["replicates"]],
            "metrics": {k: v["mean"] for k, v in interaction["metrics"].items()},
            "cost_interaction": deepcopy(interaction.get("cost_interaction"))})

    def abstain(self, task, descriptors, event_id, reason):
        """Keep missing support alongside graph evidence without updating any gain."""
        if not event_id.startswith('factorial/'):
            raise ValueError('only training experiments may update unresolved graph support')
        self.data.setdefault('unresolved', {}).setdefault(event_id, {
            'task_id': task.task_id, 'factors': sorted(d['factor_id'] for d in descriptors.values()),
            'descriptors': deepcopy(descriptors), 'reason': reason, 'quality_gain': None,
            'qualification': 'Unresolved joint experiment, not a negative factor or interaction.'})

    @staticmethod
    def estimate(entry, options):
        rows = list((entry or {}).get("observations", {}).values())
        if not rows:
            return {"mean": 0., "uncertainty": options["prior_std"], "task_support": 0,
                    "experiment_count": 0, "metric_means": {}}
        by_task = {}
        for row in rows:
            by_task.setdefault(row["task_id"], []).append(row)
        means = [statistics.mean(statistics.mean(r["values"]) for r in group) for group in by_task.values()]
        # Repeated adaptive experiments on one task do not create independent tasks.
        between = statistics.stdev(means) / math.sqrt(len(means)) if len(means) > 1 else 0.
        within = max(statistics.stdev(r["values"]) / math.sqrt(len(r["values"]))
                     if len(r["values"]) > 1 else options["prior_std"] for r in rows)
        dims = sorted({k for r in rows for k in r["metrics"]})
        metrics = {k: statistics.mean(statistics.mean(r["metrics"][k] for r in group if k in r["metrics"])
                     for group in by_task.values() if any(k in r["metrics"] for r in group)) for k in dims}
        return {"mean": statistics.mean(means), "uncertainty": max(options["min_uncertainty"],
                    options["prior_std"] / math.sqrt(len(means) + 1), between, within),
                "task_support": len(means), "experiment_count": len(rows), "metric_means": metrics}

    def predict(self, descriptors, options):
        keys = sorted(d["factor_id"] for d in descriptors)
        def term(table, exact_key, transferable):
            exact = self.estimate(table.get(exact_key), options)
            if exact["task_support"]:
                return {**exact, "source": "exact"}
            rows = {}
            if options["structural_backoff"]:
                for entry_key, entry in table.items():
                    if transferable(entry):
                        rows.update({entry_key + "/" + k: v for k, v in entry["observations"].items()})
            pooled = self.estimate({"observations": rows}, options)
            if pooled["task_support"] >= options["backoff_min_tasks"]:
                pooled["uncertainty"] = max(options["prior_std"], pooled["uncertainty"]) * 2
                return {**pooled, "source": "structural_backoff"}
            return {**exact, "source": "prior"}
        parts = [term(self.data["nodes"], d["factor_id"],
                      lambda e, d=d: d.get("transfer_id") is not None and e.get("transfer_id") == d["transfer_id"])
                 for d in descriptors]
        transfer_keys = sorted(d.get("transfer_id", d["factor_id"]) for d in descriptors)
        parts.append(term(self.data["edges"], stable_hash(keys)[:24],
                          lambda e: e.get("transfer_factors") == transfer_keys))
        mean = sum(p["mean"] for p in parts)
        uncertainty = sum(p["uncertainty"] for p in parts)
        bounded = dimensional.predict(self, descriptors, options)
        return {"dimension_evidence": bounded, "predicted_gain_from_anchor": mean, "uncertainty": uncertainty,
                "acquisition": mean + options["exploration_beta"] * uncertainty,
                "terms": parts, "exact_terms": sum(p["source"] == "exact" for p in parts),
                "backoff_terms": sum(p["source"] == "structural_backoff" for p in parts),
                "prior_terms": sum(p["source"] == "prior" for p in parts), "qualification": "Empirical acquisition heuristic, not a calibrated confidence bound."}

    def view(self, options, context=None):
        def costs(entry):
            by_task = {}
            for row in entry["observations"].values():
                data = row.get("cost_effect") or row.get("cost_interaction")
                if data:
                    values = {k: (data[k]["mean"] if isinstance(data[k], dict) else data[k])
                              for k in ("calls", "generated_seconds", "cost_penalty_delta", "net_gain")}
                    by_task.setdefault(row["task_id"], []).append(values)
            return {"cost_task_support": len(by_task), "cost_means": {
                k: statistics.mean(statistics.mean(row[k] for row in rows) for rows in by_task.values())
                for k in ("calls", "generated_seconds", "cost_penalty_delta", "net_gain")} if by_task else None}
        nodes = [{"factor_id": key, "descriptor": {k: v for k, v in entry.items() if k not in {"observations", "bounded_observations"}},
                  **self.estimate(entry, options), **costs(entry),
                  "dimension_evidence": dimensional.summarize(entry.get("bounded_observations", {}))}
                 for key, entry in sorted(self.data["nodes"].items())
                 if context is None or entry["context"] == context]
        ids = {n["factor_id"] for n in nodes}
        edges = [{"edge_id": key, "factors": entry["factors"], **self.estimate(entry, options), **costs(entry),
                  "dimension_evidence": dimensional.summarize(entry.get("bounded_observations", {}))}
                 for key, entry in sorted(self.data["edges"].items()) if set(entry["factors"]) <= ids]
        for row in nodes + edges:
            bounded = row.get('dimension_evidence')
            if bounded:
                row['mean'] = bounded['quality']['mean']
                row['metric_means'] = bounded['measured_metric_gains']
                row['quality_bounds'] = [bounded['quality']['lower'], bounded['quality']['upper']]
                row['task_support'] = bounded['task_support']
                cost = bounded.get('cost')
                if cost:
                    row['cost_means'] = {**cost, 'net_gain': cost['net_gain_lower'] if
                        cost['net_gain_lower'] == cost['net_gain_upper'] else None}
                    row['cost_task_support'] = bounded['task_support']
        return {"nodes": nodes, "edges": edges, "version": self.data["version"],
                "unresolved_experiments": list(self.data.get('unresolved', {}).values()),
                "unresolved_count": len(self.data.get('unresolved', {})),
                "scope": "train-only task-balanced empirical evidence"}


def decode_pool(raw, task, parent, executor, config, frontier):
    options = search_options(config)
    if not isinstance(raw, dict) or set(raw) != {"anchor", "factors"}:
        raise ValueError("active proposal needs exactly anchor and factors")
    if not isinstance(raw["factors"], list) or not 2 <= len(raw["factors"]) <= options["pool_size"]:
        raise ValueError("factor pool outside configured bounds")
    anchor = decode_graph(raw["anchor"])
    condition_only(parent, anchor)
    validate_candidate(anchor, parent, executor, "graph", config["max_nodes"], config["max_edits"])
    check_local_candidate(parent, anchor, frontier)
    factors, errors, seen, signatures = [], [], set(), set()
    for index, item in enumerate(raw["factors"]):
        try:
            if not isinstance(item, dict) or set(item) != {"id", "graph", "strategy"}:
                raise ValueError("factor needs id, graph, strategy")
            key = item["id"]
            if not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", key) or key in seen:
                raise ValueError("factor IDs must be unique snake_case strings")
            seen.add(key)
            graph = decode_graph(item["graph"])
            if not changes(anchor, graph):
                raise ValueError("empty conditioning factor")
            signature = stable_hash(graph_payload(graph))
            if signature in signatures:
                raise ValueError("duplicate factor graph")
            signatures.add(signature)
            strategy = validate_strategy(item["strategy"], task)
            condition_only(anchor, graph)
            validate_candidate(graph, anchor, executor, "graph", config["max_nodes"], config["max_edits"])
            local = check_local_candidate(parent, graph, frontier)
            factors.append({"id": key, "graph": graph, "strategy": strategy, "repair": local})
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            errors.append({"factor_index": index, "error": str(exc)})
    from evovideo_skill.story_contracts import validate_story_graph
    validate_story_graph(task, anchor)
    for factor in factors:
        validate_story_graph(task, factor["graph"])
    return anchor, factors, errors


def select_pair(task, parent, anchor, factors, records, evidence, executor, config, frontier, remaining):
    options, context = search_options(config), context_view(task, records)
    ranked, rejected, combinations_by_id = [], [], {}
    for a, b in combinations(factors, 2):
        pair_id = "+".join(sorted([a["id"], b["id"]]))
        try:
            joint = merge_factors(anchor, a["graph"], b["graph"])
            condition_only(anchor, joint)
            validate_candidate(joint, anchor, executor, "graph", config["max_nodes"], config["max_edits"])
            from evovideo_skill.story_contracts import validate_story_graph
            validate_story_graph(task, joint)
            repair = check_local_candidate(parent, joint, frontier)
            graphs = {"anchor": anchor, "a": a["graph"], "b": b["graph"], "joint": joint}
            # Conservative full-cell reservations, excluding an already evaluated parent.
            # Runtime hash-checked replay may reduce this bound further.
            calls, seconds, seen = 0, 0., {stable_hash(graph_payload(parent))}
            for graph in graphs.values():
                key = stable_hash(graph_payload(graph))
                if key not in seen:
                    c, s = generation_credits(task, graph)
                    calls += c * len(config["evaluation_seeds"])
                    seconds += s * len(config["evaluation_seeds"])
                    seen.add(key)
            if calls > remaining["calls"] or seconds > remaining["seconds"]:
                raise ValueError("insufficient budget for conservative complete factorial reservation")
            descriptors = {label: factor_descriptor(task, anchor, graphs[label], context) for label in ("a", "b")}
            prediction = evidence.predict(list(descriptors.values()), options)
            objective = cost_options(config)
            cost_profiles = {k: profile(task, g, objective) for k, g in graphs.items()}
            parent_cost = profile(task, parent, objective)
            joint_cost, anchor_cost = cost_profiles["joint"], cost_profiles["anchor"]
            deployment_penalty = penalty(joint_cost, objective) - penalty(parent_cost, objective)
            anchor_penalty = penalty(joint_cost, objective) - penalty(anchor_cost, objective)
            # Cost to BUY evidence is separate from cost to DEPLOY one selected graph.
            experiment_cost = (calls / parent_cost["baseline_calls"] + seconds / parent_cost["baseline_generated_seconds"]) / (4 * len(config["evaluation_seeds"]))
            prediction["quality_acquisition"] = prediction["acquisition"]
            prediction["cost_tradeoff"] = {"objective": objective, "graphs": cost_profiles,
                "parent": parent_cost, "joint_delta_to_parent": delta(parent_cost, joint_cost),
                "deployment_penalty_to_parent": deployment_penalty,
                "predicted_net_gain_from_anchor": prediction["predicted_gain_from_anchor"] - anchor_penalty,
                "experiment_cost_index": experiment_cost,
                "experiment_penalty": objective["experiment_weight"] * experiment_cost,
                "shared_anchor_quality_gain": "unknown; measured separately against parent"}
            if objective["enabled"]:
                prediction["acquisition"] -= deployment_penalty + objective["experiment_weight"] * experiment_cost
            from evovideo_skill import conditioning_bargaining as bargaining
            if bargaining.options(config)['enabled']:
                if any(r.get('status') == 'evidence_incomplete' for r in records):
                    # A missing parent objective is not a zero bargaining score.
                    # Use the existing exploration/cost heuristic, never claim a
                    # measured bargaining gain. Hard deployment caps still apply.
                    o = bargaining.options(config)
                    if (joint_cost['normalized_calls'] > o['max_call_ratio'] or
                            joint_cost['normalized_seconds'] > o['max_second_ratio']):
                        raise ValueError('joint graph exceeds bargaining deployment cost limits')
                    prediction['bargaining'] = {'status': 'unresolved_parent', 'gain': None,
                        'qualification': 'Exploration/cold-cost ranking only; incomplete parent has no bargaining score.'}
                else:
                    negotiation = bargaining.acquisition(records, prediction, joint_cost,
                        graph_payload(parent) == graph_payload(anchor), config)
                    if 'cost:over_budget' in negotiation['optimistic']['violations']:
                        raise ValueError('joint graph exceeds bargaining deployment cost limits')
                    prediction['bargaining'] = negotiation
                    prediction['acquisition'] = negotiation['acquisition']
            bounded = prediction.get('dimension_evidence')
            if bounded is not None:
                schedule = dimensional.acquisition(bounded, config)
                prediction['dimension_acquisition'] = schedule
                # This replaces only exploration ranking, after all hard cost gates.
                # It does not enter paired_effect, preservation, KS winner or admission.
                prediction['acquisition_before_dimension_learning'] = prediction['acquisition']
                prediction['acquisition'] = schedule['index']
                if objective['enabled']:
                    prediction['acquisition'] -= deployment_penalty + objective['experiment_weight'] * experiment_cost
            affected = set(repair["impact"]["affected_nodes"])
            affected_calls, affected_seconds = generation_credits(task,
                ToolPathGraph("affected", "affected", "", [], [n for n in joint.nodes if n.node_id in affected], []))
            other_outputs = {span["node_id"] for span in frontier.get("output_spans", [])} - set(frontier.get("targets", []))
            joint_strategy = {"name": "joint_" + stable_hash([descriptors[k]["factor_id"] for k in ("a", "b")])[:16],
                "instruction": "Combine two compatible interventions: " + a["strategy"]["instruction"][:800] + " / " + b["strategy"]["instruction"][:800],
                "hypothesis": "Joint conditioning may improve quality or expose a conflict; use the measured interaction evidence.",
                "risks": list(dict.fromkeys(a["strategy"]["risks"] + b["strategy"]["risks"]))[:8],
                "required_references": {k: max(a["strategy"]["required_references"].get(k, 0), b["strategy"]["required_references"].get(k, 0))
                    for k in a["strategy"]["required_references"].keys() | b["strategy"]["required_references"].keys()}}
            # Two factors can each require one image but consume different images.
            # Preserve the union's minimum asset requirements in the portable strategy.
            bound_refs = set()
            def collect(value):
                if isinstance(value, dict):
                    for key, item in value.items():
                        if key == "reference_ids" and isinstance(item, list):
                            bound_refs.update(x for x in item if isinstance(x, str))
                        elif key == "reference_id" and isinstance(item, str):
                            bound_refs.add(item)
                        else:
                            collect(item)
                elif isinstance(value, list):
                    for item in value:
                        collect(item)
            collect(graph_payload(joint))
            refs = {r.get("id"): r.get("kind") for r in task.metadata.get("h3_references", [])}
            for kind in ("image", "video", "audio"):
                count = sum(refs.get(key) == kind for key in bound_refs)
                if count:
                    joint_strategy["required_references"][kind] = max(count, joint_strategy["required_references"].get(kind, 0))
            strategies = {"a": a["strategy"], "b": b["strategy"], "joint": validate_strategy(joint_strategy, task)}
            ranked.append({"pair_id": pair_id, "factor_ids": [a["id"], b["id"]], **prediction,
                           "cold_budget_bound": {"calls": calls, "seconds": seconds}, "repair": repair,
                           "joint_affected_budget": {"calls": affected_calls, "seconds": affected_seconds},
                           "other_outputs_affected": sorted(affected & other_outputs)})
            combinations_by_id[pair_id] = (graphs, strategies, descriptors)
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            rejected.append({"pair_id": pair_id, "error": str(exc)})
    ranked.sort(key=lambda r: (-r["acquisition"], len(r["other_outputs_affected"]),
                              r["joint_affected_budget"]["seconds"], r["cold_budget_bound"]["seconds"], r["pair_id"]))
    selected = ranked[0]["pair_id"] if ranked else None
    if ranked and options["selection"] == "random":
        # Same bounded legal pool and factorial cost checks; reproducible random control.
        rng = random.Random(stable_hash([task.task_id, graph_payload(parent), context]))
        selected = rng.choice(sorted(r["pair_id"] for r in ranked))
    return (combinations_by_id.get(selected), {"selected_pair": selected, "ranked_pairs": ranked,
        "rejected_pairs": rejected, "context": context,
        "selection_mode": options["selection"],
        "evidence_coverage": {"candidate_pairs": len(ranked),
            "pairs_with_exact_evidence": sum(r["exact_terms"] > 0 for r in ranked),
            "pairs_with_backoff_evidence": sum(r["backoff_terms"] > 0 for r in ranked),
            "selected_sources": next(([t["source"] for t in r["terms"]] for r in ranked if r["pair_id"] == selected), [])},
        "evidence_hash": stable_hash(evidence.data), "candidate_scope": "bounded legal pairs from one LLM pool"})
