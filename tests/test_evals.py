import json
from pathlib import Path

import pytest

from evals.run_evals import run_check
from evals.scoring import contains_any, entity_recall, extract_numbers, number_present


@pytest.mark.parametrize("text,expected", [
    ("Revenue was $1,619,590.", 1619590),
    ("about 1.62M in total", 1620000),
    ("West: 1.6 million", 1600000),
    ("grew 18.4% year over year", 18.4),
    ("a drop of -3.5 points", -3.5),
    ("4.63K orders", 4630),
])
def test_extract_numbers(text, expected):
    assert any(abs(v - expected) < 1e-6 for v in extract_numbers(text))


def test_number_present_tolerance():
    assert number_present("total 4.63M", 4_629_770, rel_tol=0.01)
    assert not number_present("total 4.2M", 4_629_770, rel_tol=0.01)
    assert number_present("up 18%", 18.4, abs_tol=1.0)


def test_entity_helpers():
    assert contains_any("The WEST region leads", ["west"])
    assert entity_recall("Acme Corp and C0002 lead", [("Acme Corp", "C0001"), ("Other", "C0002"), ("X", "Y")]) == 2 / 3


def test_cases_file_ground_truth_sql_runs(catalog):
    cases = json.loads((Path(__file__).resolve().parents[1] / "evals" / "cases.json").read_text())
    assert len({c["id"] for c in cases}) == len(cases)
    for case in cases:
        for check in case["checks"]:
            if "sql" in check:
                assert not catalog.query(check["sql"]).df.empty, case["id"]


def test_run_check_on_a_scripted_turn(catalog):
    from analyst.agent.core import DataAnalystAgent
    from analyst.llm.fake import ScriptedProvider

    provider = ScriptedProvider([
        [("run_sql", {"sql": "SELECT 1 AS x", "purpose": "p"})],
        "West leads with $1.62M.\n\n**Reasoning:**\n- summed revenue",
    ])
    turn = DataAnalystAgent(provider, catalog).ask("q")
    ok, _ = run_check({"type": "entity", "sql": "SELECT 'West'"}, [turn], catalog)
    assert ok
    ok, _ = run_check({"type": "number", "sql": "SELECT SUM(revenue) FROM sales WHERE lower(region)='west'",
                       "rel_tol": 0.02}, [turn], catalog)
    assert ok
    assert run_check({"type": "tool", "tool": "run_sql"}, [turn], catalog)[0]
    assert run_check({"type": "reasoning"}, [turn], catalog)[0]
