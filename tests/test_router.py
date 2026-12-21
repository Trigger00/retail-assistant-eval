import json
import unittest
from pathlib import Path

from assistant_eval.evidence import contract_suite
from assistant_eval.routing import (
    REVIEW,
    dataset,
    evaluate,
    experiment,
    fit,
    route,
    scores,
    select_threshold,
)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = dataset()
        cls.metrics, cls.rows = experiment()

    def test_pair_isolation(self):
        ids = [{x["group"] for x in batch} for batch in self.data.values()]
        self.assertEqual(len(set().union(*ids)), sum(len(i) for i in ids))
        for batch in self.data.values():
            for i in range(0, len(batch), 2):
                left, right = batch[i : i + 2]
                self.assertEqual(left["group"], right["group"])
                self.assertEqual(left["expected"], right["expected"])
                self.assertEqual((left["language"], right["language"]), ("en", "es"))

    def test_repeated_phrases_and_unsupported_training(self):
        all_text = [x["text"].casefold() for rows in self.data.values() for x in rows]
        self.assertEqual(len(set(all_text)), 258)
        self.assertNotIn(REVIEW, [x["expected"] for x in self.data["train"]])

    def test_threshold_is_inclusive(self):
        item = {"candidate": "price", "score": 0.6}
        self.assertEqual(route(item, 0.6), "price")
        self.assertEqual(route(item, 0.61), REVIEW)

    def test_review_costs(self):
        rows = [
            {"candidate": "price", "score": s, "expected": target}
            for s, target in (
                (0.3, "price"),
                (0.5, "review"),
                (0.9, "stock"),
                (0.8, "price"),
            )
        ]
        x = evaluate(rows, 0.6)
        self.assertEqual(x["cost"], 6)
        self.assertEqual(x["routed"], 2)
        self.assertEqual(x["correct_routes"], 1)
        self.assertEqual(x["unsupported_deferred"], 1)

    def test_validation_optimum(self):
        p = self.metrics["policy"]
        grid = self.metrics["validation_grid"]
        self.assertEqual(
            p["threshold"],
            min(grid, key=lambda x: (x["cost"], x["wrong_routes"], x["threshold"]))[
                "threshold"
            ],
        )

    def test_unseen_vocabulary(self):
        train = self.data["train"]
        model = fit(train)
        threshold, _ = select_threshold(scores(model, self.data["dev"]))
        row = scores(model, [{"text": "%%%"}])[0]
        self.assertEqual(route(row, threshold), REVIEW)

    def test_summary_matches_checked_in_copy(self):
        path = Path(__file__).resolve().parents[1] / "results" / "summary.json"
        result = {k: v for k, v in self.metrics.items() if k != "validation_grid"}
        result["contracts"] = contract_suite()[0]
        self.assertEqual(result, json.loads(path.read_text()))

    def test_test_set_accounting(self):
        for result in [
            self.metrics["baseline"],
            self.metrics["policy"],
            *self.metrics["languages"].values(),
        ]:
            self.assertEqual(
                result["routed"], result["correct_routes"] + result["wrong_routes"]
            )
            self.assertEqual(
                result["cases"],
                result["routed"]
                + result["supported_deferred"]
                + result["unsupported_deferred"],
            )
        self.assertEqual(len(self.rows), 80)
        self.assertEqual(self.metrics["policy"]["routed"], 52)
        self.assertEqual(self.metrics["policy"]["wrong_routes"], 2)
        self.assertEqual(self.metrics["baseline"]["wrong_routes"], 22)
