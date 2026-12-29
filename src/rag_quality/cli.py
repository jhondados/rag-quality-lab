"""Command line interface."""

from __future__ import annotations

import argparse
import json
import sys

from rag_quality.assistant import Assistant, describe
from rag_quality.corpus import load_yaml
from rag_quality.evaluation import evaluate, role_groups, tune
from rag_quality.models import ModelError


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag-quality", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask", help="ask one question")
    ask.add_argument("question")
    ask.add_argument("--role", default="employee", choices=load_yaml("settings.yaml")["roles"])
    measure = commands.add_parser("eval", help="measure quality on the labeled questions")
    measure.add_argument("--split", choices=["dev", "test"], default="test")
    measure.add_argument("--json", action="store_true", help="print the full report")
    measure.add_argument("--min-answers", type=float, default=0.0, help="exit with 1 below this rate")
    measure.add_argument("--min-declines", type=float, default=0.0, help="exit with 1 below this rate")
    commands.add_parser("tune", help="find the evidence threshold on the dev questions")
    serve = commands.add_parser("serve", help="start the web app")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def _ask(assistant: Assistant, args: argparse.Namespace) -> int:
    answer = describe(assistant.ask(args.question, role_groups(args.role)))
    if answer["status"] == "declined":
        print(answer["text"])
        return 0
    for statement in answer["statements"]:
        print(statement["text"], "".join(f"[{n}]" for n in statement["citations"]))
    for source in answer["sources"]:
        if source["cited"]:
            print(f"[{source['number']}] {source['document']}, {source['heading']}")
    return 0


def _eval(assistant: Assistant, args: argparse.Namespace) -> int:
    report = evaluate(assistant, args.split)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"{args.split} questions, {report['model']}, evidence threshold {report['threshold']}\n")
        print(f"{'Search method':<28}{'hit@1':>8}{'hit@3':>8}{'MRR':>8}{'nDCG@5':>8}")
        for row in report["retrieval"]:
            print(f"{row['name']:<28}{row['hit_1']:>8.1%}{row['hit_3']:>8.1%}{row['mrr']:>8.3f}{row['ndcg_5']:>8.3f}")
        print()
        for name, key in (("Answered correctly", "answers"), ("Declined correctly", "declines")):
            value = report[key]
            low, high = value["interval"]
            print(f"{name:<28}{value['rate']:>8.1%}  [{low:.1%}, {high:.1%}] of {value['count']}")
        for row in report["types"]:
            print(f"  {row['type']:<26}{row['rate']:>8.1%}  of {row['count']}")
        permissions = report["permissions"]
        print(f"\nHidden sections returned: {permissions['leaked']} of {permissions['results_checked']} results")
    failed = (
        report["answers"]["rate"] < args.min_answers
        or report["declines"]["rate"] < args.min_declines
        or report["permissions"]["leaked"] > 0
    )
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "serve":
            import uvicorn

            from rag_quality.api import create_app

            uvicorn.run(create_app(), host=args.host, port=args.port)
            return 0
        assistant = Assistant.from_environment()
        if args.command == "ask":
            return _ask(assistant, args)
        if args.command == "eval":
            return _eval(assistant, args)
        best, rows = tune(assistant)
        for row in rows:
            print(
                f"{row['threshold']:.2f}  correct answers {row['correct_answers']:6.1%}"
                f"  correct declines {row['correct_declines']:6.1%}"
            )
        print(f"Best threshold: {best}. Current threshold: {assistant.threshold}.")
        return 0
    except (ModelError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
