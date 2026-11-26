from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evovideo_skill.paper.protocol import price_graph, read_json, requirement_summary, summarize_cohort


def node(name, deps=(), kind="generate", seconds=10):
    return {"id": name, "kind": kind, "dependencies": list(deps),
            "parameters": {"seed": 42, "model": "fixture", "prompt": name}, "seconds": seconds}


class PaperProtocolTests(unittest.TestCase):
    def test_dependency_closure_and_non_generation_cost(self):
        nodes = [node("a"), node("frame", ["a"], "extract", 0), node("b", ["frame"]),
                 node("unrelated"), node("movie", ["a", "b"], "compose", 0)]
        got = price_graph(nodes, ["movie"])
        self.assertEqual(got["generation_calls"], 2)
        self.assertEqual(got["requested_video_seconds"], 20)
        self.assertNotIn("unrelated", got["required_nodes"])

    def test_exact_cache_and_changed_upstream_invalidates_suffix(self):
        nodes = [node("a"), node("b", ["a"])]
        old = price_graph(nodes, ["b"])
        self.assertEqual(price_graph(nodes, ["b"], old["fingerprints"].values())["generation_calls"], 0)
        new = deepcopy(nodes); new[0]["parameters"]["prompt"] = "changed"
        self.assertEqual(price_graph(new, ["b"], old["fingerprints"].values())["generation_calls"], 2)
        self.assertEqual(price_graph(nodes, ["b"], [old["fingerprints"]["a"]])["generation_calls"], 1)

    def test_cycles_missing_dependencies_and_duplicate_nodes_are_rejected(self):
        for nodes in [[node("a", ["b"]), node("b", ["a"])], [node("a", ["missing"])],
                      [node("a"), node("a")]]:
            with self.assertRaises(ValueError): price_graph(nodes, ["a"])

    def test_invalid_numeric_costs_and_unbound_cache(self):
        for value in [True, -1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError): price_graph([node("a", seconds=value)], ["a"])
        with self.assertRaises(ValueError): price_graph([node("a")], ["a"], ["a"])

    def test_failure_dominates_missing_and_unknown(self):
        self.assertEqual(requirement_summary(["x", "y"], {"x": "F"})["status"], "F")
        got = requirement_summary(["x", "y"], {"x": "S"})
        self.assertEqual(got["status"], "U")
        self.assertEqual((got["support_lower"], got["support_upper"]), (.5, 1))

    def test_missing_cases_stay_in_denominator_and_equal_story_weight(self):
        got = summarize_cohort({"short": ["x"], "long": ["a", "b", "c"]}, {"short": {"x": "S"}})
        self.assertEqual(got["N"], 2)
        self.assertEqual(got["strict"], {"S": 1, "F": 0, "U": 1})
        self.assertEqual(got["case_mean_support_lower"], .5)

    def test_extra_labels_and_silent_numeric_scores_are_rejected(self):
        for labels in [{"unexpected": "S"}, {"x": 1}, {"x": None}]:
            with self.assertRaises(ValueError): requirement_summary(["x"], labels)

    def test_duplicate_json_and_nonfinite_values_are_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.json"
            for raw in ['{"x":1,"x":2}', '{"x":NaN}']:
                path.write_text(raw)
                with self.assertRaises(ValueError): read_json(path)


if __name__ == "__main__": unittest.main()
