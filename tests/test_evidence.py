import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from assistant_eval.evidence import catalog, contract_suite, create, record, validate

ROOT = Path(__file__).resolve().parents[1]


class ReplyTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        create(self.db)
        fixture = json.loads((ROOT / "data/valid.json").read_text(encoding="utf-8"))
        self.ctx = {**fixture["context"], "intent": "price"}
        self.proposal = fixture["proposal"]
        self.facts = catalog()

    def write(self, **changes):
        return record(self.db, self.ctx, {**self.proposal, **changes}, 360, self.facts)

    def test_schema_rejects_optional_invented_text(self):
        self.assertEqual(self.write(free_text="Always free"), "invalid_fields")
        self.assertEqual(validate(self.ctx, None, 360, self.facts), "invalid_fields")

    def test_missing_fields(self):
        for k in self.proposal:
            incomplete = self.proposal.copy()
            del incomplete[k]
            self.assertEqual(
                validate(self.ctx, incomplete, 360, self.facts), "invalid_fields"
            )

    def test_freshness_boundary_and_future_snapshots(self):
        for when, expected in (
            (349, "outside_freshness_window"),
            (350, "verified"),
            (365, "verified"),
            (366, "outside_freshness_window"),
        ):
            self.assertEqual(
                validate(self.ctx, self.proposal, when, self.facts), expected
            )

    def test_distinguish_bool_zero_and_float(self):
        p = {
            "item": "tea",
            "site": "north",
            "intent": "stock",
            "snapshot": "v17",
            "unit": "units",
            "value": 0,
        }
        ctx = {**self.ctx, "intent": "stock", "site": "north"}
        self.assertEqual(validate(ctx, p, 360, self.facts), "verified")
        for x in (False, 0.0, "0"):
            self.assertEqual(
                validate(ctx, {**p, "value": x}, 360, self.facts), "wrong_value"
            )

    def test_correct_number_for_wrong_site(self):
        self.assertEqual(self.write(value=595), "wrong_value")
        self.assertEqual(self.write(value=595, site="north"), "wrong_site")
        self.assertEqual(
            self.db.execute("SELECT COUNT(*) FROM approved").fetchone()[0], 0
        )

    def test_missing_catalog_key_and_unsupported_intent(self):
        self.assertEqual(
            validate({**self.ctx, "site": "unknown"}, self.proposal, 360, self.facts),
            "no_evidence",
        )
        self.assertEqual(
            validate({**self.ctx, "intent": "review"}, self.proposal, 360, self.facts),
            "requires_review",
        )

    def test_retry_after_rejection_then_conflicting_request(self):
        self.assertEqual(self.write(value=595), "wrong_value")
        self.assertEqual(self.write(), "stored")
        self.assertEqual(self.write(), "already_stored")
        self.ctx["question"] = "What is the price for another size?"
        self.assertEqual(self.write(), "request_conflict")
        saved = self.db.execute("SELECT answer FROM approved").fetchall()
        self.assertEqual([json.loads(x[0]) for x in saved], [self.proposal])

    def test_retry_rechecks_freshness(self):
        self.write()
        self.assertEqual(
            record(self.db, self.ctx, self.proposal, 500, self.facts),
            "outside_freshness_window",
        )

    def test_file_backed_retry(self):
        with tempfile.TemporaryDirectory() as folder:
            for expected in ("stored", "already_stored"):
                db = sqlite3.connect(Path(folder) / "replies.sqlite")
                try:
                    create(db)
                    self.assertEqual(
                        record(db, self.ctx, self.proposal, 360, self.facts), expected
                    )
                finally:
                    db.close()

    def test_missing_request_id(self):
        self.ctx["request_id"] = " "
        with self.assertRaises(ValueError):
            self.write()

    def test_fixed_fault_matrix(self):
        stats, cases = contract_suite()
        self.assertEqual(
            stats,
            {"valid": 16, "invalid_blocked": 128, "retries_ignored": 16, "records": 16},
        )
        self.assertEqual(len(cases), 144)
        self.assertTrue(all(c["expected"] == c["actual"] for c in cases))
