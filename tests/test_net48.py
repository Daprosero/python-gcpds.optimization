"""ng_case48 from MPNG: the converted workbook matches the data statement, and the demand bands hold."""
import numpy as np
import pandas as pd

from CLRPINN import mpng, net48

CASE = net48.pr.real.DATA_DIR.parent.parent / "CLRPINN" / "Data" / "Redes" / "mpng" / "ng_case48.m"


def test_converted_workbook_matches_the_data_statement():
    s = mpng.read_case(CASE)
    assert (len(s["node.info"]), len(s["pipe"]), len(s["comp"]), len(s["well"]), len(s["sto"])) == (48, 43, 8, 9, 3)
    dem = s["node.dem"].values.sum(axis=1)
    assert (dem > 0).sum() == 22 and np.isclose(dem.sum(), 2060) and np.isclose(s["well"]["Imax"].sum(), 3850)
    assert float(s["bases"]["fbase"][0]) == 100 and float(s["bases"]["pbase"][0]) == 500


def test_committed_workbook_is_the_conversion_of_the_case():
    s = mpng.read_case(CASE)
    x = pd.ExcelFile(net48.net_path())
    for name, df in s.items():
        np.testing.assert_allclose(pd.read_excel(x, sheet_name=name).values.astype(float), df.values.astype(float))


def test_scenario_totals_stay_in_their_bands_and_demand_only_at_demand_nodes():
    dem, cap = net48.nominal()
    for tip, (lo, hi) in net48.BANDS.items():
        X = net48.scenario_demands(tip, n=500)
        r = X.sum(axis=1) / cap
        assert r.min() >= lo - 1e-4 and r.max() <= hi + 1e-4
        assert np.all(X[:, dem == 0] == 0) and np.all(X[:, dem > 0] > 0)
    np.testing.assert_array_equal(net48.scenario_demands("S", n=50), net48.scenario_demands("S", n=50))


def test_ipopt_flow_layout_matches_the_incidence_matrix_on_both_networks():
    from CLRPINN import feasibility as fz
    from RPINN import ipopt_runs
    for net, path in (("8", ipopt_runs.net_path("8")), ("48", net48.net_path())):
        X = (net48.scenario_demands("S", n=1)[0] if net == "48"
             else np.load(net48.pr.real.DATA_DIR / "v1-paper-run" / "S" / "split" / "8_test.npy")[0])
        r = ipopt_runs.solve_sample(net, X, weymouth="smooth")
        assert r["status"] == "ok" and len(r["F"]) == fz.network(str(path))["w"].shape[1]
