"""Invariants of the CL-RPINN gas model: every flow bounded and every node balanced by construction."""
import numpy as np
import pandas as pd
import pytest
import scipy.io as sio

tf = pytest.importorskip("tensorflow")

from RPINN import model_real_data_ as v1  # noqa: E402
from CLRPINN import model as v2  # noqa: E402
from keras import Model  # noqa: E402

REDES = v2.DATA_DIR / "Redes"
NETS = {"8": (REDES / "ng_case8.xlsx", 0), "18": (REDES / "ng_caseCol_18.xlsx", 8)}


def _real_demand(net, scenario="M"):
    path, k = NETS[net]
    z = sio.loadmat(v2.DATA_DIR / scenario / "MAPE" / "inputs_P.mat")["inputs"][0][k]
    return str(path), np.asarray(z, dtype="float32")


def _flows(path, z, sd, seed=0, classes=("Res",)):
    sh = v2.read_network(path)
    A, lo, hi = v2.augmented_network(sh, classes)
    raw = np.random.default_rng(seed).normal(0.0, sd, size=(len(z), A.shape[1])).astype("float32")
    f = v2.BalancedFlows(A, lo, hi)([tf.constant(raw), tf.constant(z)]).numpy().astype("float64")
    hi_s = np.concatenate([np.broadcast_to(hi[~np.isnan(hi)], (len(z), int((~np.isnan(hi)).sum()))), z], axis=1)
    return f, A, lo, hi_s


@pytest.mark.parametrize("net", ["8", "18"])
@pytest.mark.parametrize("sd", [0.5, 15.0])
def test_real_samples_are_bounded_and_balanced(net, sd):
    path, z = _real_demand(net)
    f, A, lo, hi = _flows(path, z, sd)
    scale = z.sum(1).max()
    assert (f >= lo - 1e-4).all() and (f <= hi + 1e-4).all()
    b = np.hstack([-z.sum(1, keepdims=True), z])
    assert np.abs(f @ A.T - b).max() / scale < 1e-4


def test_several_sources_share_the_supply():
    # Three nodes in a line, a source at each end: 1 -- 2 -- 3, demand at node 2.
    sheets = {
        "inf": pd.DataFrame({"node_id": [1, 2, 3]}),
        "well": pd.DataFrame({"node": [1, 3], "Imin": [5.0, 0.0], "Imax": [30.0, 20.0]}),
        "pipe": pd.DataFrame({"fnode": [1, 2], "tnode": [2, 3], "Fg_min": [-40.0, -40.0], "Fg_max": [40.0, 40.0]}),
        "comp": pd.DataFrame({"fnode": [], "tnode": [], "fmaxc": []}),
        "dc": pd.DataFrame({f"al_{k}": [1.0] * 3 for k in v2.DEMAND_CLASSES}),
        "sto": pd.DataFrame({"node": []}),
    }
    A, lo, hi = v2.augmented_network(sheets, ("Res",))
    z = np.array([[0.0, 35.0, 0.0], [0.0, 60.0, 0.0]], dtype="float32")
    raw = np.random.default_rng(1).normal(0, 2, size=(2, A.shape[1])).astype("float32")
    f = v2.BalancedFlows(A, lo, hi)([tf.constant(raw), tf.constant(z)]).numpy()
    s, u = f[:, :2], f[:, 4:]
    assert (s >= [5.0, 0.0]).all() and (s <= np.array([30.0, 20.0]) + 1e-4).all()
    np.testing.assert_allclose(s.sum(1) + u.sum(1), z.sum(1), rtol=1e-5, atol=1e-4)
    # The layer guarantees balance and bounds only; how much to ration is the cost loss's job.
    assert u[1].sum() >= 10.0 - 1e-3  # 60 demanded, 50 available: at least the deficit
    assert (s[0] > 0.5).all()  # both sources supply when one alone would do


def test_gradient_reaches_the_raw_outputs():
    path, z = _real_demand("8")
    z = tf.constant(z[:64])
    sh = v2.read_network(path)
    A, lo, hi = v2.augmented_network(sh, ("Res",))
    raw = tf.Variable(np.random.default_rng(2).normal(0, 1, size=(64, A.shape[1])).astype("float32"))
    with tf.GradientTape() as tape:
        f = v2.BalancedFlows(A, lo, hi)([raw, z])
        loss = tf.reduce_sum(f * tf.constant(v2.cost_vector(sh)[:A.shape[1]]))
    g = tape.gradient(loss, raw).numpy()
    assert np.isfinite(g).all() and np.abs(g).max() > 0.0


@pytest.mark.parametrize("net", ["8", "18"])
def test_balance_solver_stops_once_the_balance_closes(net):
    path, z = _real_demand(net)
    sh = v2.read_network(path)
    A, lo, hi = v2.augmented_network(sh, ("Res",))
    raw = tf.constant(np.random.default_rng(3).normal(0, 2, size=(len(z), A.shape[1])), tf.float64)
    z = tf.constant(z, tf.float64)
    early = v2.BalancedFlows(A, lo, hi, iterations=200)
    full = v2.BalancedFlows(A, lo, hi, iterations=200, tol=0.0)
    _, used = early.solve(raw, z)
    _, used_full = full.solve(raw, z)
    assert int(used_full) == 200
    assert int(used) < 200
    np.testing.assert_allclose(early([raw, z]).numpy(), full([raw, z]).numpy(), rtol=0, atol=1e-9)


@pytest.mark.parametrize("net", ["8", "48"])
def test_pipe_flow_solver_stops_once_the_loops_close(net):
    from CLRPINN import poc_runs
    path = str(poc_runs.net_path(net))
    X = poc_runs.held_out_split(net, "M", n=640)[1][:128].astype("float32")
    model = v2.flow_model_v2(path, seed=0)
    rhs = Model(model.inputs, model.get_layer("pipe_demand").output)(X)
    ps = v2.pipe_structure(v2.read_network(path))
    early = v2.PipeFlows(ps["pinv"], ps["loops"], ps["k"], dtype="float64")
    full = v2.PipeFlows(ps["pinv"], ps["loops"], ps["k"], tol=0.0, dtype="float64")
    f0 = tf.matmul(tf.cast(rhs, tf.float64), tf.constant(ps["pinv"]), transpose_b=True)
    assert int(full.solve(f0)[1]) == 50
    assert int(early.solve(f0)[1]) < 50
    # The closing implicit Newton step takes both to the same flows.
    np.testing.assert_allclose(early(rhs).numpy(), full(rhs).numpy(), rtol=0, atol=1e-9)


def test_capacity_frontier_search_matches_the_bisection_on_cut_samples():
    """The Newton frontier search returns the bisection's pressure factor, feasible, in far fewer steps."""
    from CLRPINN import poc_runs
    path = str(poc_runs.net_path("48"))
    X = poc_runs.held_out_split("48", "D", n=640)[1][:128].astype("float32")
    model = v2.flow_model_v2(path, seed=0)
    layer = model.get_layer("capacity")
    x, f, z = (tf.cast(t, tf.float64) for t in Model(model.inputs, list(layer.input))(X))
    lim = tf.where(f >= 0, layer.f_max, layer.f_min)
    top = tf.minimum(tf.constant(1.0, tf.float64),
                     tf.reduce_min(tf.concat([lim / tf.maximum(tf.abs(f), 1e-12), tf.ones_like(f[:, :1])], 1), 1)) ** 2
    drop = f * tf.abs(f) / layer.k
    fits = layer._feasible(drop, top)
    cut = ~fits.numpy()
    assert cut.sum() > 10
    a, b = tf.zeros_like(top), top
    for _ in range(50):
        m = 0.5 * (a + b)
        ok = layer._feasible(drop, m)
        a, b = tf.where(ok, m, a), tf.where(ok, b, m)
    s, fits_search = layer._frontier(drop, top)
    s = s.numpy()
    np.testing.assert_array_equal(fits_search.numpy(), fits.numpy())
    assert layer._feasible(drop, tf.constant(s)).numpy().all()
    np.testing.assert_allclose(np.sqrt(s[cut]), np.sqrt(a.numpy()[cut]), rtol=0, atol=1e-8)
    layer.bisections = 5
    np.testing.assert_allclose(layer._frontier(drop, top)[0].numpy()[cut], s[cut], rtol=0, atol=1e-12)


def _ipopt(net, scenario="M"):
    path, k = NETS[net]
    load = lambda name: np.asarray(sio.loadmat(v2.DATA_DIR / scenario / "MAPE" / name)["inputs"][0][k], float)
    return str(path), load("inputs_P.mat"), load("Flujos_P.mat")


@pytest.mark.parametrize("net", ["8", "18"])
def test_pipe_flows_reproduce_ipopt_given_its_injections(net):
    path, z, F = _ipopt(net)
    sh = v2.read_network(path)
    w = v1.gen_w(sh["inf"], sh["well"], sh["pipe"], sh["comp"], sh["dc"], sh["sto"])
    nw, npi = len(sh["well"]), len(sh["pipe"])
    Bq = w[:, nw:nw + npi]
    rhs = z - (F @ w.T - F[:, nw:nw + npi] @ Bq.T)
    ps = v2.pipe_structure(sh)
    f = v2.PipeFlows(ps["pinv"], ps["loops"], ps["k"])(tf.constant(rhs.astype("float32"))).numpy()
    assert np.abs(f - F[:, nw:nw + npi]).max() < 1e-3


def _predict(net, n=256, scenario="M", gain=1.0):
    path, z = _real_demand(net, scenario)
    z = z[:n]
    model = v2.flow_model_v2(path)
    if gain != 1.0:  # saturate every raw output the closures receive
        for name in ("raw_sources", "raw_comps", "raw_levels"):
            layer = model.get_layer(name)
            layer.set_weights([gain * v for v in layer.get_weights()])
        bn = model.get_layer("raw_unsupplied")
        gamma, beta, *stats = bn.get_weights()
        bn.set_weights([gain * gamma, gain * beta, *stats])
    return path, z, model, model.predict(z, verbose=False, batch_size=512)


def _assert_physically_exact(path, z, F, P):
    sh = v2.read_network(path)
    F, P = F.astype("float64"), P.astype("float64")
    scale = z.sum(1).max()
    assert v2.node_balance_residual(path, F, z).max() / scale < 1e-4
    nw, npi, nc, N = len(sh["well"]), len(sh["pipe"]), len(sh["comp"]), len(sh["inf"])
    s, f, c, u = F[:, :nw], F[:, nw:nw + npi], F[:, nw + npi:nw + npi + nc], F[:, nw + npi + nc:][:, :N]
    assert (s >= sh["well"]["Imin"].values - 1e-3).all() and (s <= sh["well"]["Imax"].values + 1e-3).all()
    assert (c >= -1e-3).all() and (c <= sh["comp"]["fmaxc"].values + 1e-3).all()
    assert (u >= -1e-3).all() and (u <= z + 1e-3).all()
    assert (f >= sh["pipe"]["Fg_min"].values - 1e-3).all() and (f <= sh["pipe"]["Fg_max"].values + 1e-3).all()
    i, j = sh["pipe"]["fnode"].values - 1, sh["pipe"]["tnode"].values - 1
    wey = (P[:, i] ** 2 - P[:, j] ** 2) - f * np.abs(f) / sh["pipe"]["Kij"].values
    assert np.abs(wey).max() / sh["inf"]["Pmax"].max() ** 2 < 1e-5
    assert (P >= sh["inf"]["Pmin"].values - 1e-3).all() and (P <= sh["inf"]["Pmax"].values + 1e-3).all()
    ci, cj = sh["comp"]["fnode"].values - 1, sh["comp"]["tnode"].values - 1
    ratio = P[:, cj] / P[:, ci]
    assert (ratio >= 1 - 1e-5).all() and (ratio <= sh["comp"]["ratio"].values + 1e-5).all()


@pytest.mark.parametrize("gain", [1.0, 30.0, 100.0])
@pytest.mark.parametrize("scenario", ["S", "M", "D"])
@pytest.mark.parametrize("net", ["8", "18"])
def test_model_state_is_physically_exact(net, scenario, gain):
    path, z, _, out = _predict(net, n=None, scenario=scenario, gain=gain)
    _assert_physically_exact(path, z, out["F"], out["P"])


def test_capacity_scale_rations_when_pipes_bind():
    path, z, model, _ = _predict("18", n=None)
    theta = Model(model.input, model.get_layer("capacity").output[2]).predict(z, verbose=False, batch_size=512)
    assert ((theta >= 0.0) & (theta <= 1.0)).all()
    assert (theta < 1.0 - 1e-6).any()  # network 18: pipes bind before supply runs out


@pytest.mark.parametrize("net", ["8", "18"])
def test_model_trains_on_cost_alone(net):
    path, z, model, _ = _predict(net)
    history = model.fit(z, {"Cost": np.zeros((len(z), 1), "float32")}, batch_size=32, epochs=1, verbose=0)
    assert np.isfinite(history.history["loss"]).all()


def test_gradients_cross_every_closure():
    path, z, model, _ = _predict("8", n=64)
    x = tf.constant(z)
    with tf.GradientTape(persistent=True) as tape:
        out = model(x, training=False)
        cost, pressure = tf.reduce_sum(out["Cost"]), tf.reduce_sum(out["P"])
    for layer, target in (("raw_unsupplied", cost), ("raw_comps", cost), ("raw_levels", pressure)):
        grads = [g for g in tape.gradient(target, model.get_layer(layer).trainable_variables) if g is not None]
        assert grads and all(np.isfinite(g.numpy()).all() for g in grads)
        assert max(np.abs(g.numpy()).max() for g in grads) > 0.0


def test_zone_fed_by_two_compressors_is_a_general_zone_graph():
    sheets = v2.read_network(str(NETS["8"][0]))
    comp = sheets["comp"].copy()
    comp.loc[len(comp)] = comp.iloc[1]          # a second compressor into the same zone
    sheets["comp"] = comp
    z = v2.zone_structure(sheets)
    assert not z["tree"] and sorted(z["order"]) == list(range(int(z["zone"].max()) + 1))


def test_directed_compression_cycle_is_refused():
    sheets = v2.read_network(str(NETS["8"][0]))
    comp = sheets["comp"].copy()
    back = comp.iloc[1].copy()
    back["fnode"], back["tnode"] = 4, 2          # zone of nodes 4-8 back into the zone of nodes 1-2
    comp.loc[len(comp)] = back
    sheets["comp"] = comp
    with pytest.raises(ValueError, match="loop between zones"):   # still one feeder per zone: tree path
        v2.zone_structure(sheets)
    twice = comp.copy()
    twice.loc[len(twice)] = comp.iloc[0]                            # zone 3 now fed twice: general path
    sheets["comp"] = twice
    with pytest.raises(ValueError, match="directed compression cycle"):
        v2.zone_structure(sheets)


def test_general_layer_reproduces_the_tree_layer_on_a_tree():
    path, _ = NETS["8"]
    sh = v2.read_network(str(path))
    z, pipes = v2.zone_structure(sh), v2.pipe_structure(sh)
    rng = np.random.default_rng(0)
    f = tf.constant(rng.normal(0, 5, (64, len(sh["pipe"]))), tf.float64)
    raw = tf.constant(rng.normal(0, 2, (64, int(z["zone"].max()) + 1)), tf.float64)
    tree = v2.ZonePressures(z["zone"], z["offset"], z["feeds"], z["order"], z["lo2"], z["hi2"], pipes["k"],
                            dtype="float64")([f, raw]).numpy()
    general = v2.GeneralZonePressures(z["zone"], z["offset"], z["feeds"], z["order"], z["lo2"], z["hi2"],
                                      pipes["k"], v2.zone_systems(z), dtype="float64")([f, raw]).numpy()
    np.testing.assert_allclose(general, tree, rtol=1e-10)


def test_two_classes_fill_their_own_user_blocks():
    path, z = _real_demand("8")
    x = np.concatenate([z[:64], 0.3 * z[64:128]], axis=1)
    model = v2.flow_model_v2(path, classes=("Res", "Ind"))
    F = model.predict(x, verbose=False)["F"]
    users = F[:, 9:9 + 6 * 8]
    assert (users[:, :8] <= x[:, :8] + 1e-4).all() and (users[:, 8:16] <= x[:, 8:] + 1e-4).all()
    assert np.abs(users[:, 16:]).max() == 0.0
    assert v2.node_balance_residual(path, F, x, ("Res", "Ind")).max() / x.sum(1).max() < 1e-4


def test_positive_source_minimum_is_refused(tmp_path):
    sheets = v2.read_network(str(NETS["8"][0]))
    out = tmp_path / "net.xlsx"
    with pd.ExcelWriter(out) as xl:
        for key, name in v2._SHEETS.items():
            df = sheets[key].copy()
            if key == "well":
                df["Imin"] = 5.0
            df.to_excel(xl, sheet_name=name, index=False)
    with pytest.raises(ValueError, match="Imin"):
        v2.flow_model_v2(str(out))


@pytest.mark.parametrize("classes", [(), ("Res", "Res"), ("Gas",)])
def test_invalid_classes_are_refused(classes):
    with pytest.raises(ValueError, match="classes"):
        v2.flow_model_v2(str(NETS["8"][0]), classes=classes)


def test_poc_run_writes_its_products_on_the_v1_samples(tmp_path):
    from CLRPINN import poc_runs
    from RPINN import paper_runs as pr
    rec = poc_runs.run_poc(tmp_path, net="8", tip="S", epochs=1, n=400, test_samples=4, verbose=0)
    d = tmp_path / "S"
    for name in ("model_8_seed0.weights.h5", "record_8_seed0.json", "pred_8_seed0.npz"):
        assert (d / name).is_file()
    pred = np.load(d / "pred_8_seed0.npz")
    _, X_test = pr.held_out_split("8", "S", n=400)
    np.testing.assert_array_equal(pred["X"], X_test[:4])
    assert pred["F"].shape[0] == 4 and pred["predict_seconds"].shape == (4,)
    assert rec["balance_max"] < 1e-4 and len(rec["epoch_seconds"]) == 1


def test_float64_prediction_passes_the_shared_check_on_the_ipopt_samples(tmp_path):
    from CLRPINN import feasibility as fz
    from CLRPINN import poc_runs
    poc_runs.run_poc(tmp_path, net="8", tip="S", epochs=1, verbose=0)
    pred = np.load(tmp_path / "S" / "pred_8_seed0.npz")
    assert pred["P"].dtype == np.float64 and len(pred["X"]) == 320
    c = fz.check(str(poc_runs.net_path("8")), pred["X"], pred["F"], pred["P"])
    assert c["solved"].all(), {k: float(c[k].max()) for k in fz.FAMILIES}


@pytest.mark.parametrize("floatx", ["float32", "float64"])
def test_tree_networks_predict_exactly_what_the_poc_model_predicted(floatx):
    """Golden outputs of the net-8 proof-of-concept weights, frozen at commit 9537792 before the general zone closure.

    float32 stays byte-identical. float64 agrees to 1e-12: since the loop-flow solver stops once
    its loops close, the last bit of a float64 flow can differ (measured 3.6e-15).
    """
    from pathlib import Path
    from RPINN import paper_runs as pr
    data = Path(__file__).parent / "data"
    gold = np.load(data / "clrpinn_poc_8_S_golden.npz")
    tf.keras.backend.set_floatx(floatx)
    try:
        m = v2.flow_model_v2(str(NETS["8"][0]), seed=pr._seed(0, "clrpinn", "8", "S"))
        m.load_weights(str(data / "clrpinn_poc_8_S_seed0.weights.h5"))
        out = m.predict(gold["X"].astype(floatx), verbose=0)
    finally:
        tf.keras.backend.set_floatx("float32")
    for k in ("F", "P", "Cost"):
        if floatx == "float32":
            np.testing.assert_array_equal(out[k], gold[f"{k}_{floatx}"])
        else:
            np.testing.assert_allclose(out[k], gold[f"{k}_{floatx}"], rtol=0, atol=1e-12)


def _net48():
    from CLRPINN import net48
    return str(net48.net_path()), net48


def test_ng_case48_untrained_outputs_pass_the_shared_check():
    from CLRPINN import feasibility as fz
    path, net48 = _net48()
    tf.keras.backend.set_floatx("float64")
    try:
        m = v2.flow_model_v2(path, seed=0)
        X = np.concatenate([net48.scenario_demands(t, n=32) for t in "SMD"]).astype("float64")
        o = m.predict(X, verbose=0)
    finally:
        tf.keras.backend.set_floatx("float32")
    c = fz.check(path, X, o["F"], o["P"])
    assert c["solved"].all(), {k: float(c[k].max()) for k in fz.FAMILIES}


def test_ng_case48_gradient_reaches_the_level_outputs_and_trains():
    path, net48 = _net48()
    m = v2.flow_model_v2(path, seed=0)
    X = net48.scenario_demands("D", n=64)
    with tf.GradientTape() as tape:
        out = m(X, training=True)
        psum = tf.reduce_sum(out["P"])
    g = tape.gradient(psum, m.get_layer("raw_levels").kernel)
    assert g is not None and float(tf.reduce_max(tf.abs(g))) > 0
    h = m.fit(X, {"Cost": np.zeros((len(X), 1), "float32")}, epochs=2, batch_size=32, verbose=0)
    assert np.isfinite(h.history["loss"]).all()


def test_poc_run_on_ng_case48_uses_its_demand_bands(tmp_path):
    from CLRPINN import net48, poc_runs
    rec = poc_runs.run_poc(tmp_path, net="48", tip="D", epochs=1, n=400, test_samples=3, verbose=0)
    pred = np.load(tmp_path / "D" / "pred_48_seed0.npz")
    np.testing.assert_array_equal(pred["X"], net48.held_out_split("D", n=400)[1][:3])
    assert rec["balance_max"] < 1e-6 and pred["P"].dtype == np.float64


def test_pressure_capacity_factor_carries_the_implicit_derivative():
    """dtheta/df of the bisection frontier matches central finite differences on ng_case48."""
    path, net48 = _net48()
    tf.keras.backend.set_floatx("float64")
    try:
        m = v2.flow_model_v2(path, seed=0)
        X = net48.scenario_demands("D", n=16).astype("float64")
        sub = tf.keras.Model(m.inputs, [m.get_layer("decisions").output, m.get_layer("pipe_flows").output])
        dec, f = (tf.constant(a) for a in sub(X))
        layer = m.get_layer("capacity")
        z = tf.constant(X)
        v = tf.constant(np.random.default_rng(1).normal(size=f.shape))
        with tf.GradientTape() as tape:
            tape.watch(f)
            theta = layer([dec, f, z])[2]
        g = tf.reduce_sum(tape.gradient(theta, f) * v, axis=1).numpy()
        h = 1e-4
        up, dn = layer([dec, f + h * v, z])[2], layer([dec, f - h * v, z])[2]
        fd = ((up - dn)[:, 0] / (2 * h)).numpy()
    finally:
        tf.keras.backend.set_floatx("float32")
    binds = theta.numpy()[:, 0] < 0.999
    assert binds.any() and np.abs(g[binds]).max() > 0
    np.testing.assert_allclose(g[binds], fd[binds], rtol=1e-3, atol=1e-8)


def test_poc_run_applies_a_compressed_learning_rate_schedule(tmp_path):
    import json
    from CLRPINN import poc_runs
    rec = poc_runs.run_poc(tmp_path, net="8", tip="S", epochs=4, n=400, test_samples=2, verbose=0, lr_epochs=(1, 2, 3))
    assert rec["lr_epochs"] == [1, 2, 3]
    assert json.loads((tmp_path / "S" / "record_8_seed0.json").read_text())["lr_epochs"] == [1, 2, 3]


def test_weight_regularization_can_be_switched_off(tmp_path):
    import json
    from CLRPINN import poc_runs

    poc_runs.main(["--out", str(tmp_path / "off"), "--epochs", "1", "--samples", "400", "--test-samples", "2",
                   "--reg", "0"])
    off = json.loads((tmp_path / "off" / "S" / "record_8_seed0.json").read_text())
    assert off["reg"] == 0
    assert off["loss"]["loss"] == pytest.approx(off["loss"]["Cost_loss"])

    on = poc_runs.run_poc(tmp_path / "on", net="8", tip="S", epochs=1, n=400, test_samples=2, verbose=0)
    assert on["reg"] == 1e-4
    assert on["loss"]["loss"][0] > on["loss"]["Cost_loss"][0] + 1e-3


def test_isolated_run_trains_checks_and_records_what_it_ran(tmp_path, monkeypatch):
    import json
    import sys
    from CLRPINN import kaggle_runs

    monkeypatch.setattr(kaggle_runs, "pinned_python", lambda: (sys.executable, None))
    monkeypatch.setenv("FORGE_RUN_MODE", "smoke")
    monkeypatch.chdir(tmp_path)
    res = kaggle_runs.run_isolated(out=str(tmp_path), net="8", tip="S", seed=1, reg=0.0, epochs=1, samples=400,
                                   test_samples=2)
    assert (res["net"], res["tip"], res["seed"], res["reg"], res["epochs"]) == ("8", "S", 1, 0, 1)
    assert res["samples"] == 2 and res["solved"] == 2
    assert json.loads((tmp_path / "summary.json").read_text()) == res
    assert json.loads((tmp_path / "shard.json").read_text())["summary"] == res
    rec = json.loads((tmp_path / "S" / "record_8_seed1.json").read_text())
    assert rec["reg"] == 0 and rec["epochs"] == 1 and rec["n"] == 400
    assert (tmp_path / "S" / "pred_8_seed1.npz").exists()


def test_isolated_run_raises_when_the_training_fails(tmp_path, monkeypatch):
    import subprocess
    import sys
    from CLRPINN import kaggle_runs

    monkeypatch.setattr(kaggle_runs, "pinned_python", lambda: (sys.executable, None))
    with pytest.raises(subprocess.CalledProcessError):
        kaggle_runs.run_isolated(out=str(tmp_path), tip="no-such-scenario")
    assert not (tmp_path / "summary.json").exists()


def test_remote_run_leaves_its_evidence_stamp_and_a_local_run_does_not(tmp_path, monkeypatch):
    import json
    import subprocess
    from pathlib import Path
    from CLRPINN import kaggle_runs

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FORGE_RUN_MODE", raising=False)
    assert kaggle_runs.write_stamp({"solved": 2}) is None
    assert not (tmp_path / "shard.json").exists()

    monkeypatch.setenv("FORGE_RUN_MODE", "smoke")
    stamp = json.loads(kaggle_runs.write_stamp({"solved": 2}).read_text())
    repo = Path(kaggle_runs.__file__).resolve().parents[2]
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    assert stamp["evidence"]["commit"] == head.stdout.strip()
    assert stamp["environment"]["device"]["kind"] == "cpu" and stamp["environment"]["device"]["name"]
    assert stamp["mode"] == "smoke" and stamp["summary"] == {"solved": 2}
    assert (tmp_path / "shard.json").exists()
