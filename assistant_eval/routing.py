"""Select a route or request review. The test split stays out of model selection."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline

DATA = Path(__file__).resolve().parents[1] / "data" / "questions.psv"
ROUTES = ("stock", "price", "delivery", "returns")
REVIEW = "review"
WRONG_ROUTE = 5


def dataset():
    splits = {"train": [], "dev": [], "test": []}
    seen = set()
    with DATA.open(encoding="utf-8") as src:
        for group, row in enumerate(csv.DictReader(src, delimiter="|"), start=1):
            split, expected = row["split"], row["intent"]
            if expected not in (*ROUTES, REVIEW) or (
                split == "train" and expected == REVIEW
            ):
                raise ValueError(f"Unexpected label on pair {group}")
            for lang in ("en", "es"):
                text = row[lang].strip()
                key = " ".join(text.lower().split())
                if not text or key in seen:
                    raise ValueError(f"Blank or repeated phrase on pair {group}")
                seen.add(key)
                splits[split].append(
                    {
                        "group": group,
                        "language": lang,
                        "text": text,
                        "expected": expected,
                    }
                )
    return splits


def fit(train):
    # Words capture short phrases, subwords can match inflection and spelling variants.
    features = FeatureUnion(
        [
            ("words", TfidfVectorizer(strip_accents="unicode", ngram_range=(1, 2))),
            (
                "chars",
                TfidfVectorizer(
                    analyzer="char_wb", strip_accents="unicode", ngram_range=(3, 5)
                ),
            ),
        ]
    )
    model = make_pipeline(
        features, LogisticRegression(C=6.0, solver="lbfgs", max_iter=500)
    )
    return model.fit([x["text"] for x in train], [x["expected"] for x in train])


def scores(model, examples):
    prob = model.predict_proba([x["text"] for x in examples])
    return [
        {
            **x,
            "candidate": str(model.classes_[int(np.argmax(p))]),
            "score": round(float(max(p)), 6),
        }
        for x, p in zip(examples, prob, strict=True)
    ]


def route(record, threshold):
    return record["candidate"] if record["score"] >= threshold else REVIEW


def evaluate(records, threshold):
    correct = wrong = sent = withheld = 0
    for row in records:
        actual = route(row, threshold)
        if actual == REVIEW:
            if row["expected"] == REVIEW:
                withheld += 1
            else:
                sent += 1
        elif actual == row["expected"]:
            correct += 1
        else:
            wrong += 1
    return {
        "threshold": threshold,
        "cases": len(records),
        "correct_routes": correct,
        "wrong_routes": wrong,
        "supported_deferred": sent,
        "unsupported_deferred": withheld,
        "routed": correct + wrong,
        "cost": wrong * WRONG_ROUTE + sent,
    }


def select_threshold(dev):
    # Determine the policy only from validation. Ties prefer fewer wrong routes.
    grid = [evaluate(dev, k / 100) for k in range(25, 101, 5)]
    best = min(grid, key=lambda p: (p["cost"], p["wrong_routes"], p["threshold"]))
    return best["threshold"], grid


def experiment():
    splits = dataset()
    model = fit(splits["train"])
    threshold, grid = select_threshold(scores(model, splits["dev"]))
    test = scores(model, splits["test"])
    decisions = [{**ex, "decision": route(ex, threshold)} for ex in test]
    return {
        "size": {s: len(table) for s, table in splits.items()},
        "wrong_cost": WRONG_ROUTE,
        "validation_grid": grid,
        "baseline": evaluate(test, 0.0),
        "policy": evaluate(test, threshold),
        "languages": {
            lang: evaluate([x for x in test if x["language"] == lang], threshold)
            for lang in ("en", "es")
        },
    }, decisions
