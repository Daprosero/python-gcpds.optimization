# Agreed

## Ladder

<!-- position revision=experiments-cl-rpinn-experiments-on-the-mpng-8-node-and-48-node-gas-netw-v03.md sha256=b64e750d8c3a5a7ec166db50e187d1eae54acef53fd2abf9f9910d767b0901f1 derivedAt=2026-12-01T05:32:02Z session=2026-12-01-regtest target=local documents=W3sibGFiZWwiOiJwcm9wb3NhbCIsInJldmlzaW9uIjoicmVzZWFyY2gtY29uY2VwdC1hLWh5YnJpZC1ycGlubi13aXRoLWV4YWN0LW5hdHVyYWwtZ2FzLW5ldHdvcmstcGh5c2ljcy1mb3ItbXUtcjEyLm1kIiwicmV2aXNpb25TaGEyNTYiOiI5MzBhZDc1NDUyZTIzNWRkMDM5NjdlZjMxMWFhZGRjOWE5OTdlYjZlMWJjYmRhOTZjNTg1ZWRiNzU0M2UzZjA2In1d -->
- [x] 1. Regularization test rehearsal: ng_case48, scenario M, seed 0, with the 1e-4 weight regularization (control) `@rehearsal clrpinn-regctl-ng48-m-s0`
- [x] 2. Regularization test rehearsal: ng_case48, scenario M, seed 0, without weight regularization `@rehearsal clrpinn-noreg-ng48-m-s0`
- [x] 3. Regularization test rehearsal: ng_case48, scenario M, seed 1, without weight regularization `@rehearsal clrpinn-noreg-ng48-m-s1`
- [x] 4. Regularization test rehearsal: ng_case48, scenario M, seed 2, without weight regularization `@rehearsal clrpinn-noreg-ng48-m-s2`
- [x] 5. Regularization test rehearsal: ng_case48, scenario S, seed 0, without weight regularization `@rehearsal clrpinn-noreg-ng48-s-s0`
- [x] 6. Regularization test rehearsal: ng_case48, scenario D, seed 0, without weight regularization `@rehearsal clrpinn-noreg-ng48-d-s0`
- [ ] 7. The 30 full runs (tools/kaggle/fullrun/plan.json: ng_case8 and ng_case48, demand scenarios S, M and D, seeds 0 to 4, 600 epochs, Kaggle CPU, commit 620153f) have their predictions and records under CLRPINN/Results/full-run, and the E0 to E3 analysis is under CLRPINN/Results/full `@record`
<!-- /position -->


- [x] The operator approved the full experiments and their launch (protocol v03, commit 620153f) on 2026-11-28, verbatim: "aproved todo, avísame cuando esté las pruebas listas no esperes mis autorización, continúa tirnens luz verde solo para si algo extraño o crítico sucede"
