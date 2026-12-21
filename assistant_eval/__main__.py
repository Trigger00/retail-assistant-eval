"""CLI for evaluating the router and recording structured proposals."""

import argparse
import csv
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .evidence import catalog, contract_suite, create, record
from .routing import dataset, experiment, fit, route, scores, select_threshold


def export(directory):
    directory.mkdir(exist_ok=True, parents=True)
    report, rows = experiment()
    report["contracts"], cases = contract_suite()
    for name, table in (
        ("routes", rows),
        ("contracts", cases),
        ("validation", report["validation_grid"]),
    ):
        with (directory / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    report.pop("validation_grid")
    content = json.dumps(report, sort_keys=True, indent=2)
    (directory / "summary.json").write_text(content + "\n", encoding="utf-8")
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    embedded = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    (directory / "index.html").write_text(
        template.replace("@@ROWS@@", embedded), encoding="utf-8"
    )
    print(content)


def check(path, dbpath):
    """Serve one frozen local request envelope, with a trusted context."""
    envelope = json.loads(path.read_text(encoding="utf-8"))
    split = dataset()
    model = fit(split["train"])
    threshold, _ = select_threshold(scores(model, split["dev"]))
    context = envelope["context"]
    result = scores(model, [{"text": context["question"]}])[0]
    context["intent"] = route(result, threshold)
    with closing(sqlite3.connect(dbpath)) as db:
        create(db)
        status = record(
            db, context, envelope["proposal"], envelope["minute"], catalog()
        )
    print(
        json.dumps(
            {**result, "decision": context["intent"], "status": status},
            ensure_ascii=False,
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="job", required=True)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--out", type=Path, default=Path("build"))
    case = sub.add_parser("check")
    case.add_argument("file", type=Path)
    case.add_argument("--db", required=True)
    args = parser.parse_args()
    if args.job == "evaluate":
        export(args.out)
    else:
        check(args.file, args.db)


if __name__ == "__main__":
    main()
