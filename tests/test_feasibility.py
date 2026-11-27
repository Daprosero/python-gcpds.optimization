"""The shared feasibility check: an exact state passes, and each constraint family alone can fail it."""
import numpy as np
import pytest

from CLRPINN import feasibility as fz
from RPINN import paper_figures as pf

PATH = str(pf.net_path("8"))


@pytest.fixture(scope="module")
def exact():
    ip = pf.ipopt(pf.RUN, "S", "8")
    c = fz.check(PATH, ip["X"], ip["F"], ip["P"])
    k = int(np.flatnonzero(c["solved"])[0])
    return ip["X"][k:k + 1].copy(), ip["F"][k:k + 1].copy(), ip["P"][k:k + 1].copy()


def test_an_exact_state_is_solved(exact):
    X, F, P = exact
    c = fz.check(PATH, X, F, P)
    assert c["solved"].all() and max(c[k].max() for k in fz.FAMILIES) <= fz.TOL


@pytest.mark.parametrize("family", fz.FAMILIES)
def test_each_family_alone_fails_the_sample(exact, family):
    X, F, P = (a.copy() for a in exact)
    n = fz.network(PATH)
    if family == "balance":
        X[0, -1] += 0.5
    elif family == "weymouth":
        F[0, n["nW"]] += 0.5  # pipe 1 off its Weymouth flow
    elif family == "flow_bounds":
        F[0, n["nW"] + n["nT"] + n["nC"] + 6] = -1.0  # negative unsupplied gas at node 7
    elif family == "pressure":
        P[0, :] *= 1.2
    elif family == "ratio":
        P[0, n["jc"][0]] = P[0, n["ic"][0]] * (n["beta"][0] + 0.01)
    c = fz.check(PATH, X, F, P)
    assert not c["solved"].any() and c[family].max() > fz.TOL


def test_non_finite_values_are_unsolved(exact):
    X, F, P = (a.copy() for a in exact)
    P[0, 0] = np.nan
    assert not fz.check(PATH, X, F, P)["solved"].any()


def test_ipopt_star_solutions_pass_the_shared_check():
    from RPINN import ipopt_runs
    X = np.load(pf.RUN / "S" / "split" / "8_test.npy")[:3].astype(float)
    res = [ipopt_runs.solve_sample("8", x, weymouth="smooth") for x in X]
    assert all(r["status"] == "ok" for r in res)
    F = np.array([r["F"] for r in res]); P = np.array([r["P"] for r in res])
    assert fz.check(PATH, X, F, P)["solved"].all()
