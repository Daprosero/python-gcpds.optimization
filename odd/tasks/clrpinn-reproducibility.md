# CL-RPINN reproducibility package
Objective: anyone can regenerate every table, statistic and figure of the CL-RPINN paper from this repository, from committed minimal data or by re-running the experiments.
Branch: feat/clrpinn-reproducibility (from test/weight-regularization @ 73e0739). Delivery: work-unit commits; push only on the operator's request. Test runner: pytest (tests/).

## Specs
- S1 Notebooks that generate the results/tests: "los notebooks que generen los resultados o las pruebas que se hicieron".
- S2 One notebook that regenerates exactly the paper figures: "un caderno que genere exactamente las graficas del paper".
- S3 Minimal data committed, or generated: "hay que subir los datos minimos o generar los datos que producen esos resutados". Trained weights (~51 MB each) stay out of git; per-sample predictions and records (~1 MB per run) are committed.
- S4 Data-generating notebooks overwrite the committed results: "dejanod los cuadernos que genrean los datos con la mision de sobreeescribir esos results de las tablas y figuras para que sea replicable compeltamente por alguien". Each heavy notebook has a REGENERATE switch, default off (reads committed data), on (re-runs and overwrites).
- S5 README updated: "actualiar el readme". Install, notebook order, runtime/hardware, table/figure -> notebook map.
- S6 Hosting: everything in the operator's GitHub repo, no DOI ("como esta en mi repo no hay lio, no lo voy a cambiar").
- S7 Paper Code Availability updated to the new commit afterwards, keeping the 8,000-word limit (paper workspace, not this repo).

## Tasks
- T0 Map the pipeline: which script/run produced each table, statistic and figure, and its inputs (route: delegated explorer). Status: open.
- T1 Minimal data layout + export (S3). Status: open.
- T2 Notebooks 00_data .. 03_timing with REGENERATE (S1, S4). Status: open.
- T3 Notebook 04_analysis (tables + tests) (S1, S4). Status: open.
- T4 Notebook 05_paper_figures, byte-for-value identical figures (S2). Status: open.
- T5 README (S5). Status: open.
- T6 Paper Code Availability (S7). Status: open.

## Log
- L1 (2026-12-05) "sabes que falta, los notebooks que generen los resultados o las pruebas que se hicieron y un caderno que genere exactamente las graficas del paper, es decir hay que subir los datos minimos o generar los datos que producen esos resutados, dejanod los cuadernos que genrean los datos con la mision de sobreeescribir esos results de las tablas y figuras para que sea replicable compeltamente por alguien, y actualiar el readme, cómo lo ves ???"
- L2 (2026-12-05) Hosting: "como esta en mi repo no hay lio, no lo voy a cambiar, no te preocupes" -> GitHub repo only, no Zenodo.
