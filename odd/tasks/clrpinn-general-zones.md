# clrpinn-general-zones

Objective: extend the CL-RPINN zone pressure closure (and the capacity scale that uses it) to compressor-separated zones fed by more than one compressor and to cycles between zones, so CL-RPINN runs on MPNG ng_case48, without changing anything that already works on tree-shaped zone graphs. Branch `feat/v2-sources-unsupplied`. Delivery: ask-on-risk. Test runner: `PYTHONPATH=src .venv/bin/python -m pytest tests`.

## Specs

- S1 Generalize the closure: "hay que hacer ese ajsute en la nuetra par hacerla lo mas general".
- S2 Nothing that worked is lost: "debes garatizar que no se pierda lo que ya habimaos encontrado que funcionaba". Tree zone graphs (every zone fed by at most one compressor, no cycles) keep the current ZonePressures/CapacityScale code path unchanged; the net-8 proof-of-concept weights predict byte-identical outputs before and after; every existing CL-RPINN test still passes.
- S3 Design accepted ("si"): zone levels in squared pressure satisfy linear constraints (node pressure windows, compressor windows psi_a <= psi_b <= beta^2 psi_a) whose coefficients are fixed and whose right-hand sides depend on the Weymouth drops. Assumption, refined from the accepted QP-projection design: an exact Fourier-Motzkin elimination computed once at build time gives each zone its feasible interval given the levels already chosen; levels are picked by scaled sigmoids inside those intervals (no iteration); the capacity scale tests non-emptiness with the fully eliminated system.
- S4 Scope after the change: connected network, at least one source, zero minimum injection at every source; compressors may feed a zone from several zones and may form cycles between zones, but no directed compression cycle.
- S5 Documents: proposal r10 carries the new closure and scope together with the already approved changes (IPOPT*, hypotheses, v1 single-source limit in E0); protocol v02 follows.

## Tasks

- T1 [S3,S4] zone_polytope: base constraints, FM systems, directed-cycle refusal. Route: inline. Status: done (commit below).
- T2 [S1,S3] GeneralZonePressures layer and general feasibility in CapacityScale. Route: inline. Status: done (commit below).
- T3 [S2] Dispatch in flow_model_v2 (tree path untouched), golden regression on PoC weights, refusal test updated to the new scope. Route: inline. Status: done (commit below).
- T4 [S1] ng_case48 tests: build, untrained outputs pass the shared check, gradient reaches the network. Route: inline. Status: done (commit below).
- T5 [S5] Proposal r10 and protocol v02. Route: delegated (deliberation-publish / experimental-publish). Status: open.

## Log

- L1 2026-11-27 user: "hay que hacer ese ajsute en la nuetra par hacerla lo mas general pero debes garatizar que no se pierda lo que ya habimaos encontrado que funcionaba, eso ya lo hiciste en tu propuesta???" then "si" to the design (projection onto the convex polytope of zone levels, tree dispatch, byte-identical regression, r10).
- L2 2026-11-27 ng_case48 zone graph: zone 2 fed by zones 0 and 1; zone 6 fed through 3-4-5-6 and 3-7-6 (cycle). flow_model_v2 refuses it today ("zone of node 10 is fed by more than one compressor").
- L3 2026-11-27 golden frozen at 9537792 (tests/data/clrpinn_poc_8_S_*): net-8 predictions byte-identical after the change, float32 and float64. ng_case48: FM rows per step 61/36/35/30/15/12/9/6, 632 feasibility rows, built in 0.01 s; untrained float64 model passes the shared check on 96/96 S/M/D samples (Weymouth <= 2.3e-7 pu). Suite: 97 passed, 2 pre-existing failures in tests/test_smoke.py (unfilled forge placeholders).
- L4 2026-11-27 short net-48 PoC (50 epochs): 320/320 feasible in S/M/D, but the capacity-scale factor binds on 100% of samples (median 0.378 S, 0.231 D) and its pressure part carries no gradient, so the network rations most gas (cost gap to IPOPT* 228% to ~2300x). User: "si, bórralos y diseñemos el gradiente" (29 full-run notebooks deleted), then "si, adelante con el gradiente" to the design: implicit derivative of the bisection frontier, ds*/dx = -(dR/dx)/(dR/ds) on the active row, applied as s = s* + (s_hat - sg(s_hat)) so forward values stay byte-identical. User rule: after any method change, proof of concept first, then the full run, on both networks.
