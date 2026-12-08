"""End-to-end evaluation: ask the agent the benchmark questions about the sample dataset and score the answers.

Expected values are computed at run time from ground-truth SQL, so the benchmark stays correct if the
sample data is regenerated. Each case passes only if all of its checks pass.

Usage:
    python -m evals.run_evals                                  # provider from LLM_PROVIDER (default anthropic)
    python -m evals.run_evals --provider ollama --model qwen2.5:7b
    python -m evals.run_evals --cases top_region,anomalies
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analyst.agent.core import AgentTurn, DataAnalystAgent  # noqa: E402
from analyst.config import get_settings  # noqa: E402
from analyst.data.catalog import DataCatalog  # noqa: E402
from analyst.data.loader import load_csv  # noqa: E402
from analyst.llm.factory import make_provider  # noqa: E402
from evals.scoring import contains_any, entity_recall, number_present  # noqa: E402

CASES = Path(__file__).with_name("cases.json")
SAMPLES = ROOT / "data" / "samples"


def load_catalog() -> DataCatalog:
    cat = DataCatalog()
    for path in sorted(SAMPLES.glob("*.csv")):
        cat.add_table(load_csv(path.read_bytes(), path.name, existing_tables=set(cat.table_names)))
    return cat


def _full_text(turn: AgentTurn) -> str:
    return f"{turn.answer}\n{turn.reasoning}"


def run_check(check: dict[str, Any], turns: list[AgentTurn], catalog: DataCatalog) -> tuple[bool, str]:
    turn = turns[check.get("turn", -1)]
    text = _full_text(turn)
    kind = check["type"]
    if kind == "entity":
        expected = catalog.query(check["sql"]).df.iloc[0, 0]
        return contains_any(text, [str(expected)]), f"expects '{expected}'"
    if kind == "entities":
        rows = [tuple(r) for r in catalog.query(check["sql"]).df.itertuples(index=False)]
        recall = entity_recall(text, rows)
        return recall >= check.get("min_recall", 1.0), f"recall {recall:.0%} of {len(rows)}"
    if kind == "number":
        expected = float(catalog.query(check["sql"]).df.iloc[0, 0])
        ok = number_present(text, expected, rel_tol=check.get("rel_tol", 0.01), abs_tol=check.get("abs_tol", 0.0))
        return ok, f"expects ~{expected:,.2f}"
    if kind == "contains_any":
        return contains_any(text, check["values"]), f"any of {check['values'][:4]}"
    if kind == "tool":
        calls = [s for t in turns for s in t.steps if s.tool == check["tool"] and s.ok]
        for arg, allowed in check.get("args", {}).items():
            calls = [s for s in calls if s.arguments.get(arg) in allowed]
        return bool(calls), f"tool {check['tool']} {check.get('args', '')}".strip()
    if kind == "reasoning":
        return bool(turn.reasoning.strip()), "has a Reasoning section"
    raise ValueError(f"unknown check type {kind}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", default=get_settings().llm_provider)
    parser.add_argument("--model", default=None)
    parser.add_argument("--cases", default="", help="comma-separated case ids (default: all)")
    parser.add_argument("--out", default=str(ROOT / "evals" / "results"), help="directory for the JSON report")
    args = parser.parse_args()

    cases = json.loads(CASES.read_text(encoding="utf-8"))
    if args.cases:
        wanted = set(args.cases.split(","))
        cases = [c for c in cases if c["id"] in wanted]
    catalog = load_catalog()
    provider = make_provider(args.provider, model=args.model)
    print(f"Evaluating {provider.describe()} on {len(cases)} case(s)\n")

    results = []
    for case in cases:
        agent = DataAnalystAgent(provider, catalog)  # fresh memory per case
        started = time.perf_counter()
        turns = [agent.ask(q) for q in case["turns"]]
        elapsed = time.perf_counter() - started
        error = next((t.error for t in turns if t.error), None)
        checks = []
        for check in case["checks"]:
            ok, detail = (False, f"error: {error}") if error else run_check(check, turns, catalog)
            checks.append({"type": check["type"], "ok": ok, "detail": detail})
        passed = all(c["ok"] for c in checks)
        tokens = sum(t.trace.usage.total for t in turns)
        tool_errors = sum(1 for t in turns for s in t.steps if not s.ok)
        results.append({"id": case["id"], "passed": passed, "checks": checks, "seconds": round(elapsed, 1),
                        "tokens": tokens, "tool_calls": sum(len(t.steps) for t in turns), "tool_errors": tool_errors,
                        "answer": turns[-1].answer[:1500]})
        mark = "PASS" if passed else "FAIL"
        print(f"[{mark}] {case['id']:<20} {elapsed:6.1f}s  {tokens:>7,} tok  "
              + "  ".join(("+" if c["ok"] else "-") + c["type"] for c in checks))

    n_pass = sum(r["passed"] for r in results)
    n_checks = sum(len(r["checks"]) for r in results)
    n_checks_ok = sum(c["ok"] for r in results for c in r["checks"])
    summary = {
        "provider": provider.describe(), "date": datetime.now().isoformat(timespec="seconds"),
        "cases_passed": n_pass, "cases_total": len(results), "checks_passed": n_checks_ok, "checks_total": n_checks,
        "avg_seconds": round(sum(r["seconds"] for r in results) / max(len(results), 1), 1),
        "avg_tokens": round(sum(r["tokens"] for r in results) / max(len(results), 1)),
        "tool_errors": sum(r["tool_errors"] for r in results),
    }
    print(f"\nCases: {n_pass}/{len(results)} passed · checks: {n_checks_ok}/{n_checks} · "
          f"avg {summary['avg_seconds']}s · avg {summary['avg_tokens']:,} tokens · "
          f"tool errors (self-corrected or not): {summary['tool_errors']}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = out / f"eval-{provider.name}-{stamp}.json"
    path.write_text(json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8")
    print(f"Saved {path.resolve()}")
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
