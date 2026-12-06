"""The committed analysis reproduces Tables 3 and 4 of the CL-RPINN paper row for row."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "CLRPINN" / "Notebooks"))
import repro  # noqa: E402

REF = json.load(open(ROOT / "CLRPINN" / "Notebooks" / "paper_tables.json"))


def test_convergence_table_matches_paper():
    assert repro.convergence_rows() == REF["convergence"]


def test_cost_table_matches_paper():
    assert repro.cost_rows() == REF["cost"]


def test_paper_figures_match_committed_results():
    figs = repro.FIGURES
    for src, name in repro.PAPER_NAMES.items():
        assert repro.pdf_equal(figs / f"{src}.pdf", figs / "paper" / f"{name}.pdf"), name
