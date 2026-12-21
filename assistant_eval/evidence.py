"""Only a server-approved numeric fact may reach the local answer ledger.

The context and catalog come from the application. The proposal is untrusted.
This is an offline demonstration of the boundary after a tool or model call.
"""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

FILE = Path(__file__).resolve().parents[1] / "data" / "catalog.csv"
UNITS = {"stock": "units", "price": "USD cents", "delivery": "days", "returns": "days"}
FRESH_FOR = 15


def catalog():
    with FILE.open(encoding="utf-8") as src:
        return {(row["item"], row["site"]): row for row in csv.DictReader(src)}


def trusted_answer(fact, intent):
    return {
        "item": fact["item"],
        "site": fact["site"],
        "snapshot": fact["snapshot"],
        "intent": intent,
        "unit": UNITS[intent],
        "value": int(fact[intent]),
    }


def validate(context, proposal, now, facts):
    route = context["intent"]
    if route not in UNITS:
        return "requires_review"
    fact = facts.get((context["item"], context["site"]))
    if not fact:
        return "no_evidence"
    if not 0 <= now - int(fact["minute"]) <= FRESH_FOR:
        return "outside_freshness_window"
    expected = trusted_answer(fact, route)
    if type(proposal) is not dict or set(proposal) != set(expected):
        return "invalid_fields"
    for field, actual in expected.items():
        if type(proposal[field]) is not type(actual) or proposal[field] != actual:
            return "wrong_" + field
    return "verified"


def create(db):
    db.execute("""CREATE TABLE IF NOT EXISTS approved (
        request_id TEXT PRIMARY KEY NOT NULL,
        request TEXT NOT NULL,
        answer TEXT NOT NULL,
        stored_at INTEGER NOT NULL)""")


def record(db, context, proposal, now, facts):
    """Record an approved result once. Recheck freshness even on a retry."""
    request = context["request_id"]
    if type(request) is not str or not request.strip():
        raise ValueError("A stable request ID is required")
    result = validate(context, proposal, now, facts)
    if result != "verified":
        return result
    # Reconstruct the answer exclusively from authoritative values.
    answer = trusted_answer(facts[context["item"], context["site"]], context["intent"])
    payload = json.dumps(context, sort_keys=True)
    encoded = json.dumps(answer, sort_keys=True)
    with db:
        changed = db.execute(
            """INSERT INTO approved VALUES(?,?,?,?)
                            ON CONFLICT(request_id) DO NOTHING""",
            (request, payload, encoded, now),
        ).rowcount
        if changed:
            return "stored"
        previous = db.execute(
            "SELECT request,answer FROM approved WHERE request_id=?", (request,)
        ).fetchone()
        if previous != (payload, encoded):
            return "request_conflict"
        return "already_stored"


def contract_suite():
    """Falsify one property at a time. These are synthetic contract tests."""
    cases = []
    facts = catalog()
    for (item, site), fact in facts.items():
        for route in UNITS:
            context = {
                "request_id": f"{item}-{site}-{route}",
                "item": item,
                "site": site,
                "intent": route,
            }
            valid = trusted_answer(fact, route)
            scenarios = [
                ("verified", {}, 360),
                ("wrong_value", {"value": valid["value"] + 1}, 360),
                ("wrong_item", {"item": "tea" if item == "coffee" else "coffee"}, 360),
                (
                    "wrong_site",
                    {"site": "north" if site == "central" else "central"},
                    360,
                ),
                ("wrong_snapshot", {"snapshot": "v16"}, 360),
                ("wrong_unit", {"unit": "USD"}, 360),
                (
                    "wrong_intent",
                    {"intent": "returns" if route == "stock" else "stock"},
                    360,
                ),
                ("invalid_fields", {"note": "Additional unsupported promise"}, 360),
                ("outside_freshness_window", {}, 400),
            ]
            for expected, patch, now in scenarios:
                proposal = {**valid, **patch}
                actual = validate(context, proposal, now, facts)
                if actual != expected:
                    raise AssertionError((expected, actual))
                cases.append(
                    {
                        "intent": route,
                        "item": item,
                        "site": site,
                        "expected": expected,
                        "actual": actual,
                    }
                )
    db = sqlite3.connect(":memory:")
    try:
        create(db)
        accepted = duplicates = 0
        for (item, site), fact in facts.items():
            for route in UNITS:
                context = {
                    "request_id": f"{item}-{site}-{route}",
                    "item": item,
                    "site": site,
                    "intent": route,
                }
                p = trusted_answer(fact, route)
                accepted += record(db, context, p, 360, facts) == "stored"
                duplicates += record(db, context, p, 360, facts) == "already_stored"
        count = db.execute("SELECT COUNT(*) FROM approved").fetchone()[0]
    finally:
        db.close()
    return {
        "valid": accepted,
        "invalid_blocked": sum(c["actual"] != "verified" for c in cases),
        "retries_ignored": duplicates,
        "records": count,
    }, cases
