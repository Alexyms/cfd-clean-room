# System Architecture Document

**Project:** CFD Clean Room Simulation
**Status:** ECR-001 closed; the staggered Navier-Stokes solver is built and validated and is the only solver (ADR-010; the collocated solver was retired on 2026-10-02, tag `collocated-final`). ECR-002, the k-epsilon turbulence model (ADR-012), was accepted on 2026-10-04 and closed on 2026-10-15 at step 9 (prompt 58): the model on a face field (`src/scalar_scheme.py`, `src/turbulence.py`), its coupling into the transport solver (`src/solver_transport.py`) and the flow solver (`src/momentum.py`, `src/solver_staggered.py`, `src/stopping.py`), the fixed-flow outlets, the wall functions and stopping condition (e) are built, the product configuration is `configs/clean_room_default.yaml`, and ADR-012's planned-against-built table records the build; section 2 marks each requirement's verification. ECR-003, the pressure correction solver (ADR-013), was accepted on 2026-10-06 and closed on 2026-10-07: its step 1 replaced the weighted Jacobi sweep by Jacobi-preconditioned conjugate gradients (REQ-S08 amended), and its step 2 retook the laminar baseline (REQ-S02, REQ-S03). Phase status is in `docs/PROJECT_PLAN.md`.
**Last Updated:** 2026-12-10

This document is the single reference for system architecture, requirements, module interfaces, and dependency relationships. Review and test, run before each pull request as `/cfd-review` and `/cfd-test` in fresh Claude Code sessions (`.claude/commands/`), check branches against this document under the policy in `docs/REVIEW_POLICY.md`. Keep it current.

---

## 1. System Description

A from-scratch Computational Fluid Dynamics engine simulating clean room airflow and contamination transport. The system solves incompressible Navier-Stokes equations for a 2D velocity field using the Finite Volume method, then solves advection-diffusion equations for particle concentration across five size classes on top of that velocity field. An alert monitoring layer tracks contamination against ISO 14644 thresholds for reactive detection and proactive sensor placement analysis.

The simulation domain is a vertical cross-section of a semiconductor clean room with HEPA supply vents, return vents, an entry door, process equipment, and a laminar flow hood.

The product's purpose is comparative (a stakeholder need, recorded by Alex on 2026-10-09, prompt 45): the tool says where particles accumulate in the room and how a change of layout moves that. It does not defend absolute particle counts. Its product validation (VAL-018, ECR-002 step 8) asks for the deposition hotspots and the ranking of layouts to be stable under grid refinement, under the two k-epsilon variants, and across the turbulent Schmidt number's literature range (0.2 to 1.3). Amended 2026-10-15 (Alex, prompt 56): the variant clause is closed, the product running the standard variant with VAL-020's caveat (turbulence over the equipment tops about 30% high, inflating turbulent mixing and absolute deposition there by a similar factor in every layout), so VAL-018 asks for the hotspots and the ranking of layouts to be stable under grid refinement (160x60 against 320x120) and across the turbulent Schmidt number's range (0.2 to 1.3).

Amended 2026-10-15 (Alex, prompt 58, before the Phase 3 gate): the comparative claim is stated per metric, not by one combined score. Step 8's single score (process-top deposition) ranked the deliberately poor layout best because it sweeps the litho-top emission across the room past the hood entry; the tool's job is a robust ranking on whatever the designer cares about, and a combined score defined now would be fitted to the result. The Phase 3 gate report (`docs/reports/phase3_transport_report.md`) states the claim per metric, ties included. Stated limit of the same date: VAL-021 is closed as a documented gap, since no published measurement fits a 2D slice (`docs/reports/ecr002_val021_feasibility.md`), so the transport's turbulent spreading is unvalidated against measurement until a 3D model (Phase 6) can be compared with one.

---

## 2. Requirements

Requirements are organized by subsystem. Each requirement has a unique ID, a rationale, and a traceability link to the validation test or architectural rule that verifies it.

### 2.1 Solver Requirements

Since ECR-001 step 9 (2026-09-30), "the NS solver" in this table is the staggered solver, `src/solver_staggered.py` (ADR-010), and since 2026-10-02 it is the only solver: the collocated solver it replaced was retired once the ECR had closed with it as the before-and-after baseline (section 4, Retired modules).

| ID | Requirement | Rationale | Verified By |
|----|-------------|-----------|-------------|
| REQ-S01 | The NS solver shall converge to a steady-state velocity field with residuals below a configurable tolerance. | Velocity field accuracy depends on convergence. Divergent or under-converged solutions produce meaningless transport results. Clarified 2026-09-24, not amended: under the staggered solver's `error_estimate` stopping rule (`src/stopping.py`) the configurable tolerance, `iteration_error_tol`, applies to the estimated iteration error, the velocity step times rho_hat / (1 - rho_hat) over the largest prescribed boundary velocity, with rho_hat the step's fitted geometric rate. A small step is not a small error: the error left is about the step times rho / (1 - rho), and rho approaches 1 under refinement. The velocity-step residual against `convergence_tol` stays the default rule and keeps its meaning. See `docs/reports/stopping_rule_evidence.md`, sections 4 and 9. Clarified again 2026-10-04 (ECR-002, accepted), not amended: with the turbulence model on, the `error_estimate` rule also requires the estimated iteration error of the eddy viscosity, over a scale from boundary data (the molecular viscosity plus the largest inlet eddy viscosity), below `iteration_error_tol` (condition (e)), and the rule version a solve records is 3 without (e) and 4 with it. Momentum and transport read nu_t, so a solve must not stop with it still moving (ADR-012 E). Built in ECR-002 step 6 (prompt 45, 2026-10-09): `ErrorEstimateRule(..., nu_scale=...)`, its version a property of the rule, which the solver reports (`rule_version`); every VAL-016 run stops under version 4 with (e) the last condition to hold. Clarified again 2026-10-11 (Alex, prompt 50; ADR-012 E, amended), not amended: (e)'s scale is the molecular viscosity plus the median eddy viscosity of the FLUID cells of the iterate just computed, formed every outer iteration (`stopping.viscosity_scale`) and passed with the step (`ErrorEstimateRule(..., viscosity_condition=True)`, `update(..., nu_scale=...)`), and the version with (e) on is 5. The inlet value was hundreds of times smaller than what a room with weak inlet turbulence makes, and no Annex 20 row could stop under it (`docs/reports/ecr002_val017_annex20.md`, section 5.2; `docs/reports/ecr002_rule_e_scale.md`). | VAL-001, VAL-002; with the turbulence model, tests/test_stopping.py (the (e) tests, the scale's median and its per-step use since prompt 50), tests/test_coupled_solve.py::TestWhatTheSolverExposes (the step and the scale the solver hands (e) each outer iteration, prompts 45b and 50), VAL-016 (tests/test_turbulent_channel.py), VAL-017 (the harness row `val017_216x72`) and VAL-018 (the harness row `val018_320x120`, which stops by the rule at 4,389 outer iterations on the product configuration; docs/reports/ecr002_step8_product.md, prompt 56) |
| REQ-S02 | The NS solver shall reproduce the Poiseuille flow parabolic velocity profile with L2 error < 1% on an 80x40 grid. | Validates basic FV discretization and pressure-velocity coupling against an exact analytical solution. Amended 2026-09-30 (ECR-001 step 9): the criterion returns from 2.5% to the original 1%, as ECR-001 section 6 records for the supersession of ADR-008, now that wall conditions are imposed directly on the staggered components (REQ-S12). The staggered solver measures 4.107e-4 on the uniform 80x40 grid and 3.024e-3 on the same grid clustered to a wall cell of 0.1 H / ny, and converges at order 1.99 under uniform refinement, judged without a reference (ECR-001 criteria 1, 2 and 4; `docs/reports/val001_revalidation_step7.md`, addendum, under stopping rule version 3). The 2.5% and its O(h) rationale belonged to the collocated ghost-cell walls (ADR-008), which measured 2.036e-2 against ADR-008's 2.5%; retired, tag `collocated-final`. Since ECR-003 (closed 2026-10-07) the pressure correction is solved by conjugate gradients, and the measured values are those of the `staggered-cg` rows at 311034e: 4.108e-4 uniform and 3.024e-3 clustered (`docs/reports/ecr003_step2_baseline.md`, section 4). The order 1.99 was measured under the weighted Jacobi correction and is not retaken; the measured CG-against-Jacobi field differences can move it by at most 0.003, and the realized change under CG is at most 3e-4 (section 10 there). | VAL-001 |
| REQ-S03 | The NS solver shall reproduce the lid-driven cavity centerline velocity profiles at Re = 100 with a maximum error below 2% of the lid speed against Marchi, Suero and Araki (2009), reference `marchi_2009_re100`. Ghia et al. (1982), reference `ghia_1982_re100_r2`, is reported beside it and is not scored. | Validates nonlinear advection, 2D pressure gradients, and recirculation handling. Amended 2026-09-30 (ECR-001 step 9), per the amendment of 2026-09-24 under ECR-001 criteria 3 and 3a: scored against Ghia, a correctly converging scheme meets a floor of about 0.005 in u on the vertical centerline near y = 0.85 and 0.009 in v at the jet stations by the right wall, which is Ghia's own error, and a series that must fall under refinement then fails the right answer (`docs/reports/cavity_reference_marchi.md`, section 5). The staggered solver measures u 1.057e-3 and v 7.356e-4 of the lid speed at 80x80 against Marchi, falling at second order from 20x20 (`docs/reports/val002_revalidation_step8.md`). Until 2026-09-22 the Ghia v table in use was not Ghia's (ECR-001 erratum, section 12). Since ECR-003 (closed 2026-10-07), under `staggered-cg` at 311034e: u 1.057e-3 and v 7.356e-4 of the lid speed at 80x80 (`docs/reports/ecr003_step2_baseline.md`, section 4). The second-order fall (2.24 and 2.11 in u, 2.12 and 2.07 in v) was measured under the weighted Jacobi correction and is not retaken; the measured field differences can move each order by at most 6e-4 (section 10 there). | VAL-002 |
| REQ-S04 | The velocity field shall satisfy the incompressibility constraint (divergence-free) to within configurable tolerance at every cell. | Mass conservation is fundamental. FV enforces this by construction, but numerical errors can accumulate. Clarified 2026-09-24, not amended: under the `error_estimate` stopping rule the per-cell tolerance, `mass_imbalance_tol`, is enforced at stopping. A solve is not converged until the worst absolute per-cell mass imbalance of its field is below it, which the velocity-step rule never checked. On an open domain the imbalance sets a drift of the through-flow that the velocity step does not see, and the per-cell bound alone lets that drift grow with the number of cells upstream, more on every finer grid. So the rule also requires the summed absolute imbalance, over rho times the inflow (on a closed domain rho times the velocity scale times the longer side), to be below `iteration_error_tol`. The flux through any cross-section differs from the inflow by at most the summed imbalance on one side of it, so this bounds the drift relative to the through-flow on any grid. Clarified again 2026-09-30: the rule also requires the absolute value of the signed imbalance summed over the domain, the net mass flux out of it, to be below `mass_imbalance_tol`. That is ECR-001 criterion 6's domain-sum clause at the bound the criterion names, beside the per-cell clause above. See `docs/reports/stopping_rule_evidence.md`, sections 4, 5, 9 and 10. Verification corrected 2026-09-30 (ECR-001 step 9): VAL-007 is the transport solver's conservation test (REQ-T05) and does not exist before Phase 3. The staggered VAL-001 and VAL-002 tests assert the stop `error_estimate_and_continuity`, which this tolerance gates. Clarified again 2026-10-06 (ECR-003, accepted), not amended: the corrected faces' per-cell imbalance equals the residual of the p' equation, so `pressure_rtol` bounds it relative to u*'s, and the stopping rule's per-cell condition can hold only where `pressure_rtol` times the 2-norm of b is below `mass_imbalance_tol`. Under ADR-011 G that tolerance shrinks with the smallest cell volume (3.2e-9 kg/s per metre on 200x75, 8e-10 on 400x150), and the standing norm of b at the product's converged state is not measured; the default 1e-8 met the condition on every case measured (`docs/reports/pressure_solver_ecr003.md`, sections 8 and 12). | Unit test, VAL-001, VAL-002; VAL-007 from Phase 3; tests/test_pressure.py (the identity between the residual and the corrected faces' imbalance) |
| REQ-S05 | The solver shall use the SIMPLE algorithm for pressure-velocity coupling. | Industry-standard approach. Well-documented, stable, compatible with structured grids. | Architecture review |
| REQ-S06 | The flow solve's outer iteration and the transport march's step shall have a pure NumPy reference implementation and a compiled implementation, a C++ core and later its CUDA port, called from Python through a binding (nanobind, ADR-017 B), with the fields resident in the core for a run. The NumPy reference shall remain in the codebase permanently as the ground truth for equivalence testing (REQ-N03). *Restated 2026-11-16 (ADR-017 section I, accepted by Alex); the text of 2026-04-15 named the pressure correction's inner loop, CUDA C++ and pybind11.* | NumPy reference validates physics independently of compiled code. The run profile (prompt 84) bounds a port of the inner loops alone at 2.3 to 2.8 times on a run, so the whole step moves (ADR-017 decision 2). | Integration test: tests/test_core_parity.py and the Phase 6 end-to-end benchmark (planned, ADR-017 J) |
| REQ-S07 | The solver shall use a staggered (MAC) variable arrangement with pressure at cell centers, u-velocity at east-west cell faces, and v-velocity at north-south cell faces. | Staggered arrangement provides natural pressure-velocity coupling without Rhie-Chow interpolation artifacts. Eliminates checkerboard modes by construction and enables exact discrete continuity enforcement. Required by ECR-001, whose motivating VAL-002 v-velocity error was later found to be measured against a corrupted Ghia table (ECR-001 erratum, 2026-09-22); the wall mass leak it also cites stands. | Architecture review, VAL-001, VAL-002 |
| REQ-S08 | The pressure correction equation shall be solved by the conjugate gradient method preconditioned by one V-cycle of an additive-correction multigrid, or by its diagonal on request, from p' = 0, until the residual r = b + A p', where b is the discrete divergence of u* and r is the corrected faces' mass imbalance, has a 2-norm at most `pressure_rtol` times the 2-norm of b, or at most a rounding floor of 1e-13 times F, the stopping rule's flux scale, confirmed on the true residual at exit, or until the configured iteration cap, which the correction reports. On a closed domain b is projected onto the range of the operator before the solve and the stop reads the projected residual. | Amended 2026-10-06 (ECR-003, accepted; ADR-013) and again 2026-10-14 (prompt 54), built in ECR-003 step 1 (`src/pressure.py`). The requirement's rationale was per-cell data parallelism for the GPU: each Jacobi sweep updates every cell from the previous iterate, one thread per cell. A CG iteration keeps that for its two per-cell operations, the five-point product and the diagonal preconditioner, and adds three global reductions, which GPU libraries provide; the single array operation per iteration is traded for them. Weighted Jacobi needs 28,000 to 378,000 sweeps per correction on the product mesh to reach a relative residual of 1e-3 to 3e-3; CG reaches 1e-8 in about 860 iterations, 0.16 s (`docs/reports/pressure_solver_ecr003.md`, sections 7 and 9). The floor is in the text because on a closed domain it, not the relative level, can end a correction (section 12.2 there). History: from 2026-04-15 the text read "solved using Jacobi iteration"; clarified 2026-09-22, not amended, to weighted Jacobi with w = 2/3, because the plain update has an exact -1 eigenvalue on the closed-domain system (`docs/reports/pressure_correction_step5.md`, sections 3 and 5), a clarification ADR-013 supersedes. Amended 2026-10-14 (prompt 54, Alex's decision on `docs/reports/pressure_multigrid.md`, section 8): ADR-013 decision 1's named successor, built as an option in prompt 53 (`src/multigrid.py`), is the default preconditioner: one additive-correction multigrid V-cycle per CG iteration, data-parallel per cell on every level, with the stop, the floor and the cap unchanged. The solver key `pressure_preconditioner: jacobi` selects the diagonal, which every result stored before prompt 54 used, for parity work and the Phase 6 port. | tests/test_pressure.py: CG against a dense solve on open and closed systems, the stop, the floor, the true-residual check, the cap and its flag; VAL-001 and VAL-002 under the change (ECR-003 step 2); tests/test_multigrid.py: the multigrid preconditioner's coarse operators against the dense Galerkin product, its symmetry and positivity, MG-PCG against Jacobi-PCG and a dense solve, the `jacobi` path bitwise the base loop and the absent key bitwise the multigrid correction |
| REQ-S09 | The advection term shall be discretized using the QUICK scheme (Leonard 1979) with specialized stencils at boundary-adjacent cells. | QUICK provides second-order accuracy globally on smooth flows, appropriate for the moderate-Peclet regime of cleanroom flows. Does not require first-order upwind fallback of hybrid schemes. Required by ECR-001. | VAL-001, VAL-002 |
| REQ-S10 | Under-relaxation factors for velocity (default 0.7), pressure (default 0.3) and, with the turbulence model on, the eddy viscosity (`alpha_turbulence`) shall be configurable via the YAML configuration. | SIMPLE requires under-relaxation for stability. Factors control convergence rate vs. stability tradeoff. Configurable per REQ-C01. Amended 2026-10-04 (ECR-002, accepted): the coupled iteration feeds mu_t back into momentum (ADR-012 D), so its under-relaxation is configured with the other two. `alpha_turbulence` is validated at load since ECR-002 step 1 and read from step 6. | Unit test |
| REQ-S11 | The mesh shall support independent geometric stretching in x and y directions, clustered toward both walls of an axis and mirrored about its midpoint, specified per axis by either the wall-adjacent cell width or the geometric expansion ratio, the other derived from the cell count. | Enables resolution clustering near walls without uniform refinement of the entire domain. Required by ECR-001. Amended 2026-09-30 (ECR-001 step 9) to what step 1 built. The earlier text asked for the spacing and the ratio per wall, but at a fixed cell count a symmetric geometric distribution has one free parameter (ECR-001 criterion 2 note), and the two walls of an axis share it. Clustering toward one wall of an axis only, or toward an interior region, is not built. | Unit test |
| REQ-S12 | Dirichlet velocity boundary conditions shall be imposed directly on the staggered velocity components at the physical wall location, without ghost cell interpolation. | Eliminates the O(h) wall accuracy limitation previously documented in ADR-008. Required by ECR-001. | Unit test, VAL-001 |
| REQ-S12.1 | The interpretation of configured boundary segments (which segment covers a point on a domain edge, its type, and the velocity it prescribes there) shall be implemented once and shared by every boundary imposition layer. | Derived from REQ-S12, for modularity rather than physics: the staggered velocity layer reads one configuration interpretation today, and the Phase 3 concentration layer (`src/boundary_concentration.py`, decided 2026-10-02) will be its second reader; a second copy could drift between them. | Unit test |
| REQ-S13 | The NS solver shall expose the face velocities of its last solve on their staggered storage locations: u on vertical faces [ny, nx+1], v on horizontal faces [ny+1, nx], float64, contiguous, read-only copies, whose two-face averages are the returned cell means and whose per-cell mass imbalance is `last_mass_imbalance`; when the solve stopped by `error_estimate`, that imbalance satisfies REQ-S04's per-cell and domain-sum clauses. | Proposed by ADR-011 (PR 30), section A, status Proposed. Continuity is enforced on the faces and the returned cell means are their averages, which do not carry it (ADR-010, Consequences); the transport solver advects with the face fluxes, the constancy test (REQ-T11) predicts its drift from their imbalance, and reconstructing faces from the means would give an O(h^2) imbalance the stopping rule never bounded. Adding the attribute changes no existing signature. | tests/test_solver_staggered.py::TestFaceVelocities (the first two promises, bitwise) and tests/test_solver_staggered.py::test_val001_40x20_continuity_remeasured_from_the_exposed_faces (the continuity clause, validation marker); VAL-012 (tests/test_constancy.py, planned) |
| REQ-S14 | When configured, the NS solver shall model turbulence with the k-epsilon model in the variant ADR-012 A names, adding the eddy viscosity `rho C_mu k^2 / eps` to the molecular viscosity in the momentum equation's diffusive and stress terms. | The product room runs at Re 89,500 on its height, and the laminar solver, validated at 5 and 100, does not converge on it (`docs/reports/product_case_reynolds.md`); decision 1 of 2026-10-04 chose k-epsilon. Added 2026-10-04 (ECR-002, accepted). The model on a prescribed face field built in ECR-002 step 1 (`src/turbulence.py`, both variants); its coupling into momentum is steps 4 and 6. Step 4 (prompt 43, 2026-10-08) built momentum's side: `MomentumPredictor.predict` takes a cell viscosity field with ADR-012 D's face rule and form b's stress source, and `StaggeredSolver.solve_steady` a prescribed `eddy_viscosity`, handed on as `mu + rho nu_t`; the model's field reaches it in step 6. Step 6 (prompt 45, 2026-10-09) built the coupled solve: with the turbulence section, each outer iteration predicts with the model's under-relaxed nu_t, corrects, and steps k and eps on the corrected faces (ADR-012 D's note of that date); the product room's run is prompt 46's measurement. | VAL-015 (tests/test_decaying_turbulence.py, both variants), VAL-016 (tests/test_turbulent_channel.py: the developed 2D Couette profile equals the same-grid 1D solve to 1e-4, and the model's core k is within 1% of u_tau^2 / sqrt(C_mu); the full matrix in docs/reports/probe45/), tests/test_coupled_solve.py (the first outer iteration rebuilt by hand, bitwise), VAL-018 (the harness row `val018_320x120` and docs/reports/ecr002_step8_product.md: the product room and two layouts on the exact grid pair, the ranking stable under refinement and across the Schmidt number's range; prompt 56); VAL-017 (tests/test_annex20.py: the Annex 20 case on 216x72 pinned to its record and compared with the measurements unscored, its convergence clause a strict xfail until condition (e)'s scale is decided; docs/reports/ecr002_val017_annex20.md, prompt 49) and VAL-019 (tests/test_backward_step.py: the step case's loader, data and readers; the harness row `val019_656x60`, reported and not scored until its criterion is set; docs/reports/ecr002_val019_backstep.md, prompt 52) and VAL-020 (tests/test_impinging_jet.py: the impinging jet's loader, digitised data and readers against a second computation; the harness row `val020_272x90`, reported and not scored until its criterion is set; docs/reports/ecr002_val020_impinging_jet.md, prompt 55); the momentum coupling (step 4): tests/test_viscosity_channel.py (developed flow under a viscosity varying across the channel, against its integral, second order) and tests/test_momentum.py::TestViscosityFaceRule, TestStressSource and TestFieldPathAgainstTheProbe; VAL-024's decay clause (tests/test_line_source.py::TestVal024, prompt 71: the solver's decay exponent of k in a uniform stream within 0.1 of the model's own 1 / (C_e2 - 1); the harness rows `val024_280x50` and `val024_560x100`) |
| REQ-S15 | The turbulent kinetic energy and its dissipation rate shall be positive, k > 0 and eps > 0, at every non-SOLID cell after every outer iteration. | The eddy viscosity is defined only then; ADR-012 C shows the scheme guarantees it, without clipping. Added 2026-10-04 (ECR-002, accepted). Built for the step on a prescribed field (ECR-002 step 1): KEpsilonModel.step raises PositivityError unless k and eps are positive and finite at every non-SOLID cell; the coupled solve calls it every outer iteration from step 6 (built, prompt 45), and stops on it naming the outer iteration. The argument assumes corrected faces that close every cell: a pressure correction stopped at its cap leaves them open, and the 48-row Couette run at 5,000 iterations raised it at outer iteration 6 (ADR-012 C's note of 2026-10-09). | tests/test_coupled_solve.py::TestRefusals::test_a_positivity_error_names_the_outer_iteration; every VAL-016 solve; tests/test_turbulence.py::TestPositivity (the Smith-Hutton field and a random divergence-free field with production on, both variants and both advection schemes, with the planted explicit decay as the control); the assertion in KEpsilonModel.step; VAL-015 (tests/test_decaying_turbulence.py) |
| REQ-S16 | With the turbulence model off, the NS solver shall reproduce VAL-001 and VAL-002, and the transport solver its gate rows, bitwise. | The Phase 2 gate and the Phase 3 gate rows stand on these results. The obstacle wall stencil (ADR-012 B) changes laminar results in rooms with obstacles, none of which has a validated result. Added 2026-10-04 (ECR-002, accepted); checked at each ECR-002 step that changes a solver. Step 1 changed the transport solver (its scheme moved to scalar_scheme.py): every field the transport tests' solver returned, 20,649 of them over 39 tests, the gate rows among them, hashed equal to main's, and a reordered diagonal sum changed three hashes while every test passed (results/builder35/bitwise.md, rerun after prompt 35b). Step 2 changed it again (the eddy_viscosity keyword): with no field the 43 step-taking tests of the seven transport files returned fields and budgets hashed equal to main's at 4ece52f over 20,662 steps, and a field of zeros is bitwise the None path (tests/test_solver_transport.py::TestEddyViscosityNoneAndZero; results/builder40/). Step 4 changed the flow solver (prompt 43, 2026-10-08): with no field, `val001_80x40`, `val001_80x40_stretched` and `val002_80x80` hash equal to the base (c7d88d91..., 9838d632..., a8a61e28..., this machine) at commits A (69f5323) and B2 (8068a04), the commit before the obstacle stencil and the last commit to change code (c673d2b after it changed only docstrings); B1 (44719ab) was not measured, and the cases have no SOLID cell for its stencil to act on (`TestObstacleWallStencil::test_a_room_without_obstacles_has_no_obstacle_face`); a zero eddy viscosity is bitwise the path without one, and the obstacle wall stencil changes only rooms with SOLID cells. Retaken 2026-10-14 (prompt 54): multigrid became the default pressure preconditioner, which changes every iterate, so the hashes of record under the default are now f2e5b888cb269112, 4c79ffb9def55fbb and 95efc0123aaabc55 (commit 759b3ad, this machine, `docs/reports/multigrid_default.md`); the three above are the diagonal's, kept, and the solver key `pressure_preconditioner: jacobi` reproduces them bitwise. ADR-014 step 0b (prompts 61 and 61b, 2026-10-16) changed both solvers for the equipment vents: the eleven flow hashes of record reproduce at e3ae27c (`docs/reports/adr014_step0b.md`, section 4), and the transport tests run under results/builder35/'s hash plugin at 776b36a return fields and budgets bitwise equal to origin/main's (3a06c7d) in all 60 step-taking tests main has, over 45,004 steps; the branch's six new vent tests have no counterpart (`results/builder61b/gate_cmp_776b36a.txt`). | Hashes of the VAL-001 and VAL-002 faces against main (from step 4; step 4's in its pull request); tests/test_solver_staggered.py::TestEddyViscosity and tests/test_momentum.py::TestFieldPathLimits (the None and zero paths); the transport solver's returned fields hashed against main (step 1, results/builder35/; step 2, results/builder40/); the transport gate tests unchanged |
| REQ-S17 | Walls and obstacle faces shall be treated by the wall treatment ADR-012 B names (ADR-012 decision 3; ranked first: scalable wall functions, the law of the wall evaluated no closer than the floor where it meets the linear law, y* = 11.53 for kappa 0.41 and E 9.793). | y+ on the product mesh is about 7 to 70 (ADR-012 B). Added 2026-10-04 (ECR-002, accepted). Step 4 (prompt 43, 2026-10-08) built two of its three parts: obstacle faces take the domain edge's wall stencil (half-cell distance, wall value zero, Leonard's boundary form in QUICK), and `MomentumPredictor.predict` takes the wall viscosity per wall face, domain edges and obstacle faces, through `wall_mu`; the wall function that fills it is step 6's. Step 6 (prompt 45, 2026-10-09) built the third: `TurbulenceBoundary` in `src/turbulence.py`, the wall viscosity on every wall and obstacle face, eps held and the production given in the wall cells, y*_0 computed from kappa and E. Known limitation (ADR-012 C's note of 2026-10-09): the strain in the second cell from a wall is overstated on every grid (du/dy 33% to 34% high, S^2 76% to 81%), inflating k there and, by diffusion, in the core. | VAL-016 (tests/test_turbulent_channel.py); tests/test_wall_functions.py (the wall viscosity against its formula and equal to mu at y*_0, the floor from the constants, the faces and cells that take a wall function, the wall cells' values, the corner rule under reflection, the inflow values and the start; TestTurbulenceBoundaryValues, prompt 45b: k_P the two cells' mean, y_P the half cell on a stretched mesh, the floor in the wall viscosity and the production, each edge's own wall speed); the obstacle stencil and the hook (step 4): tests/test_momentum.py::TestObstacleWallStencil, TestObstacleStencilOnEverySide, test_solid_walls_solve_as_the_domain_edges, test_an_obstacle_corner_face_adds_nothing_to_the_deferred_source and TestWallViscosity |
| REQ-S18 | A fan-set outlet shall be a fixed-flow outlet segment (`fixed_flow_outlet`): an outward normal velocity and zero tangential velocity in the flow solver, an outflow in the concentration layer, not counted as inflow. A segment states its velocity or states none; those that state none share what the stated ones leave of the discrete inflow at one face velocity, so outflow equals inflow to rounding on any mesh. With no pressure outlet in the configuration at least one fixed-flow outlet states none, and a remainder that is not positive on the mesh is refused; with a pressure outlet, every fixed-flow outlet states its velocity. A configuration with a fixed-flow outlet and no velocity inlet is refused at load (Alex, 2026-10-08, prompt 42b): its make-up air would enter through a pressure outlet. A pressure outlet keeps the zero-gradient copy, valid for developed outflow normal to the face; a configuration whose outlet cells take sideways flow drifts under it (GitHub issue 61), which is why the product's returns and hood are fixed-flow outlets. Applies with the turbulence model on or off. | Amended 2026-10-08 (ECR-002 step 3 built, prompt 42; ADR-012 decision 1 amended by Alex). As accepted on 2026-10-04 the requirement held a reversed pressure-outlet face at zero normal velocity for the iteration; that rule is not built. The outlet probe (`docs/reports/ecr002_step3_outlet_probe.md`, sections 7.3 and 7.7) measured the copy rule at every open return failing the 40x15 ladder at Re 895 and 8,950 whether the reversed faces are held shut or left open, and the pressure rising without end where outlet cells take sideways flow (GitHub issue 61); fixed-flow outlets converge at both rungs and leave the pressure still. The fan-set flows are also what the hardware does. Added 2026-10-04 (ECR-002, accepted). | VAL-001 and VAL-002 hash identically to the base (the hashes are in the pull request for prompt 42 and reproduce with `docs/reports/probe42/` and the baseline report's section 2.3 recipe); `tests/test_fixed_flow_outlet.py` (the configuration rules, the resolved velocities on a channel, the staggered faces, the concentration faces) and `tests/test_fixed_flow_product.py` (the balance to 1e-14 on four meshes, the hood's exact velocity, the shared return velocity, the pin, the concentration faces); the demonstrations of ECR-002 criterion 6 against probe arm D0 (`docs/reports/probe42/fixed42.py`) |

### 2.2 Transport Requirements

| ID | Requirement | Rationale | Verified By |
|----|-------------|-----------|-------------|
| REQ-T01 | The transport solver shall solve the advection-diffusion equation for particle concentration on the velocity field produced by the NS solver, with each class's diffusivity its Brownian coefficient plus, when the NS solver models turbulence, the turbulent particle diffusivity of REQ-T13. | Core physics coupling. Particles are carried by airflow and spread by diffusion. Amended 2026-10-04 (ECR-002, accepted): the diffusivity becomes a per-face field (ADR-012 F); with no turbulence model it is the Brownian coefficient, as before. The turbulent term is built (ECR-002 step 2, prompt 40): the solver takes an eddy viscosity field and forms the face diffusivity from it. | VAL-003 (tests/test_diffusion.py), VAL-004 (tests/test_advection.py), unchanged; tests/test_solver_transport.py and tests/test_scalar_scheme.py for the per-face diffusivity |
| REQ-T02 | The transport solver shall support five discrete particle size classes: 0.1, 0.3, 0.5, 1.0, and 5.0 um. | Spans the relevant physics regimes from diffusion-dominated to settling-dominated and maps to ISO 14644 classification sizes. Verified By amended 2026-12-11 (Alex): the unit tests named. | Unit test: tests/test_particles.py::TestParticlePhysicsUnit::test_n_classes and tests/test_config.py::TestSimConfigValid::test_particle_attributes |
| REQ-T03 | Each size class shall have independent settling velocity computed via Stokes drag with Cunningham slip correction. | Settling velocity varies by 1000x across the size range. Cunningham correction is significant below 1 um. | VAL-005; the increment's placement by tests/test_solver_transport.py and VAL-014 (tests/test_sealed_box.py) |
| REQ-T04 | Each size class shall have independent Brownian diffusion coefficient computed via Stokes-Einstein relation with Cunningham correction. | Diffusion dominates transport for sub-micron particles. | VAL-006; the operator by VAL-003 (tests/test_diffusion.py) |
| REQ-T05 | The transport solver shall conserve total particle mass to within 0.01% across all timesteps (mass in domain + mass out = mass in + mass from sources). | Basis stated 2026-11-12 (Alex): a particle counter at the ISO 14644-1 Class 5 limit resolves concentrations to about 10% (the counting statistics of a one-minute sample and the counter's efficiency at its threshold size), so a bookkeeping error below 1% of that, 0.1%, cannot change a reading; 0.01% is ten times inside it, and ADR-011 G derives `mass_imbalance_tol` from it, so it is kept. The finite-volume advection conserves by construction; the implicit diffusion solve, stopped on its largest cell residual, does not (`docs/reports/budget_residual_mechanism.md`, Phase 4's condition 1, met 2026-11-12). Its leftover is to be booked as its own budget term, the solve to stop only when a step's leftover is within its share of this limit over the run, and a run whose accumulated leftover reaches the limit to be refused (prompt 78), so the accumulated error stays below the requirement by construction and the budget, every term booked, closes to rounding as the check on numerical bugs. | VAL-007 (tests/test_conservation.py, its criterion transport.conservation_limit); the leftover's booking, share and refusal (ADR-016, prompt 78): tests/test_conservation_budget.py (the leftover, its bound, the absent argument bit for bit for transport and for k and eps, MassBudget's term, the share and the refusal) and tests/test_time_integration.py::TestConservationBudget (an 80x30 window spanning a release closed to rounding at every step and class, every step within its share and the accumulated leftover within the bound, the runner's exit 1 on a breach with the checkpoint left, an older run file read and its restart refused); `docs/reports/conservation_budget.md` |
| REQ-T06 | The transport solver shall accept an external force field parameter (v_ext) for future extension to electrostatic precipitation modeling. The parameter shall be structurally present but set to zero in v1. | Architectural extensibility per ADR-007. Avoids future refactoring of the solver interface. Note added 2026-10-03 (ADR-011 C; premise review 30 S9): the planned transport contract types v_ext as a per-class drift velocity on the staggered faces, FaceVelocities-shaped. In the Stokes regime a body force on a particle is a drift velocity through the class's mobility, which is how settling_velocity treats gravity, so a force field is converted once by its owner with ParticlePhysics and the solver adds faces. The text above is not amended. | Architecture review; tests/test_solver_transport.py (v_ext accepted, applied and bounded in stable_dt) |
| REQ-T07 | Pure diffusion from a point source shall produce a Gaussian concentration profile with L2 error < 1% vs the analytical solution. | Validates the diffusion discretization independently of advection. | VAL-003 (tests/test_diffusion.py) |
| REQ-T08 | Advection of a concentration pulse in a uniform flow shall preserve peak location to within 1 cell width and maintain pulse shape. | Validates advection discretization. Excessive numerical diffusion indicates the scheme is too dissipative. | VAL-004 (tests/test_advection.py, both rows) |
| REQ-T09 | The particles module shall compute gravitational and diffusional deposition velocity for each size class, parameterized by boundary layer thickness and surface orientation (floor, ceiling, wall). | Deposition velocity is a boundary condition input for the transport solver. Floor deposition includes gravitational settling; ceiling and wall deposition are diffusion-only. | VAL-010 |
| REQ-T10 | The particles module shall estimate HEPA filter collection efficiency for each size class via interpolation of reference efficiency data. | HEPA efficiency determines the particle removal rate at supply vent boundaries. Efficiency varies by particle size with a minimum at the most-penetrating particle size (~0.3 um). | VAL-011 |
| REQ-T11 | A spatially uniform concentration field advected by a face velocity field that meets REQ-S04's per-cell and domain-sum clauses at its stop, with every inlet carrying the same concentration and with diffusion, settling, deposition and sources switched off, shall stay uniform: after a simulated time T the largest over non-SOLID cells of a cell's relative departure from its initial value shall not exceed the largest over cells of |b_P| T / (rho V_P), where b_P is the cell's mass imbalance in that field and V_P its volume. | Proposed by ADR-011 (PR 30), section G; reworded 2026-10-03 on premise review 30 B3, B4 and S13 (the inlet clause, the per-cell form, and the product configuration moved to a deliverable). A per-cell velocity imbalance is a source or sink of particle mass (ADR-010, Consequences, For Phase 3), and a conservative face-flux scheme that is exact on a uniform field turns the stopping rule's bound into a drift rate, b_P / (rho V_P) per second in cell P. Advection alone does not preserve a uniform field at an inlet carrying a different value, so every inlet carries the uniform value. VAL-007's budget closes by telescoping on any face field and cannot see this; the two instruments are kept apart. Measured on the saved VAL-001 80x40 histories at the stop: 7.05e-9 per second in the worst cell, 0.0025% per hour (results/builder30/constancy_drift.json; the derivation is ADR-011 G). The bound is stated for face fields produced under `error_estimate`; the product configuration runs under `velocity_step` today and moves to `error_estimate` with `mass_imbalance_tol <= 1e-4 rho V_min / t_end` when the product case is measured (Alex, 2026-10-03; ADR-011 decision 6). | VAL-012 (tests/test_constancy.py) |
| REQ-T12 | Concentration shall be non-negative at every cell and every time step, and under pure advection shall never exceed the largest value present in the field and at its inlets. | Added 2026-10-03 (Alex; ADR-011 decision 4, premise review 30 S1). A concentration below zero is physically meaningless, a negative value at a sensor is a reading the monitor cannot interpret, and Phase 5 scores these fields against ISO limits. No linear scheme above first order is monotone (Godunov), so the transport solver bounds QUICK's face value with a TVD limiter under forward Euler at Courant number at most 1/2, where each update is a convex combination of neighbouring values (ADR-011 B); clipping after the step was rejected because it creates mass. The bounds are exact up to rounding, and the tests allow 1e-14 of the peak. | VAL-013 (tests/test_smith_hutton.py); VAL-004's no-negative clause (tests/test_advection.py); VAL-014 on a step front (tests/test_sealed_box.py); the implicit sink by tests/test_solver_transport.py |
| REQ-T13 | With the turbulence model on, each class's diffusivity on every interior face shall be its Brownian coefficient plus `nu_t / Sc_t`, Sc_t configurable. | The classes are tracers to the turbulence (ADR-012 F); Sc_t is configurable and 0.7 in the default configuration (ADR-012 decision 8). Added 2026-10-04 (ECR-002, accepted); built in ECR-002 step 2 (prompt 40, 2026-10-07): the face value of nu_t is the distance-weighted harmonic mean of the two cell values, zero when either is; Sc_t is the optional `transport.turbulent_schmidt`, with no default in code; a call without the field is bitwise the laminar path (REQ-S16). | tests/test_scalar_scheme.py::TestPiecewiseDiffusivity (a dense solve with a piecewise diffusivity, and its mean-diffusivity control); tests/test_solver_transport.py::TestEddyViscosityFaceRule, TestEddyViscosityRefusals, TestEddyViscosityPositivity, TestEddyViscosityNoneAndZero and TestEddyViscosityIsADiffusivity; VAL-007, VAL-012 and VAL-013 rerun with an eddy-viscosity field (the `with_an_eddy_viscosity_field` tests of tests/test_conservation.py, tests/test_constancy.py and tests/test_smith_hutton.py) |
| REQ-T14 | With the turbulence model on, the transport solver's spreading of a passive scalar released from a line source in decaying grid turbulence shall match the measured plume width in the far field within a stated allowance, the near-field width reported beside it. | VAL-024's width clause verifies no earlier requirement: REQ-T13 states the diffusivity's formula, which the solver meets by construction, and nothing required the formula to spread a scalar as a measurement does. Added 2026-10-30 (ADR-015 G, accepted by Alex). The allowance is Alex's decision of 2026-10-30 (ADR-015 A): the width within 20% of Warhaft's (1984) measured one at 20 and 50 mesh lengths downstream of the source, the stations inside the range that bears on the sensors; 5 and 10 are reported, not scored (the free fall), and 80 and 100 are reported and carried as a limit (the model's plume is about a fifth narrower than measured there). | tests/test_line_source.py::TestVal024 (VAL-024, prompt 71: the plume's width within 20% of Warhaft's (1984) measured one at 20 and 50 mesh lengths, on 280x50 in the suite; the harness rows `val024_280x50` and `val024_560x100` carry the same comparison), TestCriterion, TestReaders and TestReferenceData (the readers, the allowances and the digitised data, each against a constructed answer or the table T8 of docs/reports/probe70/digitised70c.md); the planted defects of ADR-015 A in the same file |

### 2.3 Configuration Requirements

| ID | Requirement | Rationale | Verified By |
|----|-------------|-----------|-------------|
| REQ-C01 | All simulation parameters shall be defined in a single YAML configuration file. No simulation parameter shall be hardcoded in source modules. | Lesson from Stock Transformer: scattered parameters cause synchronization failures. | Architecture review |
| REQ-C02 | The configuration loader shall validate all parameters at load time and raise clear errors for missing keys, out-of-range values, and type mismatches. | Fail fast. Do not let invalid config propagate to a solver crash 10 minutes into a run. Since 2026-10-03 (PR 31, Alex's decisions 1 to 3 on review 31) this covers a boundary segment carrying a key it does not accept, two segments overlapping on one edge, a concentration key on an inlet whose normal velocity is zero, and a NaN or infinite value wherever a number is expected: each would change the physics with no message if it loaded. | Unit test |
| REQ-C03 | Scenario configuration files shall inherit from a base configuration and override specific parameters only. | Avoids duplicating the full config for each scenario. Changes to base config automatically propagate. | Unit test (tests/test_config.py, TestScenarioInheritance and test_the_reference_scenarios_extend_the_default_room; ADR-014 step 1) |
| REQ-C04 | Physical constants (Boltzmann constant, gravity, air properties at standard conditions) shall be defined in exactly one location. | No duplication of constants across modules. | Architecture review |

### 2.4 Alert System Requirements

| ID | Requirement | Rationale | Verified By |
|----|-------------|-----------|-------------|
| REQ-A01 | The alert monitor shall read every sensor after every transport step and raise an alert at the first step whose reading is at or above the class's threshold, the reading being the channel's cumulative sum (REQ-A03), so that it adds no delay of its own to the detection latency, whose resolution is the step. | Delayed detection defeats the purpose of monitoring. Reworded 2026-10-30 (ADR-015 G, accepted by Alex): the earlier text, "detect threshold exceedance within one timestep of occurrence", holds by construction when the monitor reads every step, so no test could fail it. VAL-009 tests the alert's step against the first reading at or above threshold (ADR-015 C). Reworded 2026-11-14 (prompt 81b): the reading is the channel's sum of its class and every larger class, as REQ-A03 states and prompt 81 built; the one-step resolution is unchanged. | VAL-009 |
| REQ-A02 | Sensor locations shall be configurable via the YAML configuration. | Enables comparison of sensor placement strategies without code changes. | Unit test |
| REQ-A03 | Contamination thresholds shall be configurable per particle size class, either as a mapping by size or as an ISO 14644-1 class number from which the loader computes the limits by the standard's formula rounded to three significant figures; the product file's Class 5 values are the test. Each threshold shall be compared as the standard's cumulative limit, as a counter's channel reads it: the reading against class k's threshold is the sum of class k and every class of a larger diameter (each class standing for the particles nearest its size), so the largest class's channel is that class alone. | Different size classes have different regulatory limits, and the standard's are cumulative: Class 5 allows 3,520 particles per cubic metre at or above 0.5 um and, by the formula, 29.3 at or above 5 um (3.52 million at 0.5 um is Class 8's limit; the earlier rationale gave that figure for Class 5, corrected 2026-11-14). Reworded 2026-10-30 (ADR-015 G, accepted by Alex): "following ISO 14644-1 classification limits" is not testable without the formula (ADR-015 C). Amended 2026-11-14 (Alex's decision on prompt 80's measurement, `docs/reports/cumulative_counts.md`; ADR-015 C's amendment, built in prompt 81): the comparison is the cumulative one, which the code before it did not make. | Unit test: `tests/test_config.py` (the two forms); `tests/test_cumulative_counting.py` (the channels formed, an alert, a map, the recovery and the frames' readers opening on the sum exactly at the limit where no class alone reaches its own); `tests/test_alert_latency.py` TestCumulativeMaps (a run's maps the channels of its own fields, never later than each class's alone); `tests/test_io_manager.py` TestCountingMarks (each group's counting read back by value, an older group's missing mark read as per-class); `tests/test_placement.py` TestRank and TestAddAllClear (no ranking or role search over two countings) |
| REQ-A04 | The monitor shall report detection latency per sensor per scenario: elapsed time from event onset to first threshold exceedance at each sensor. The onset is the start of the event that carries the contamination (a replacement with a concentration, a set that gives a segment a concentration, a source, or the initial condition at t = 0); a sensor never at or above threshold within the run reports no latency and the run's end. | Core metric for reactive monitoring. Answers "how fast do we know about a contamination event?" | Integration test: `tests/test_time_integration.py` (TestArrivalMaps, ADR-015 step 3: on an 80x30 door opened twice, the run record's latencies from the monitor and from the arrival maps at the sensors' cells agree bitwise and equal the stored sensor series' rule); the rule on planted series in `tests/test_monitor.py` |
| REQ-A05 | The monitor's placement module shall score any set of sensor layouts over a set of scenario run files by stated rules (worst case, mean, coverage within a stated time), rank them, and search the stated candidate positions for the layout of a stated count that is best under a rule, exact for one and two sensors and, over the units some candidate reaches, for the worst-case rule at any count while some layout of the count detects them all (when none does, the layout returned is the mean rule's and says so), reproducible from the run files alone. | Core value of proactive design mode. Answers "where should sensors go?" Reworded 2026-10-30 (ADR-015 G, accepted by Alex): "optimal" names no rule, so the requirement states the rules and the search (ADR-015 D). Exactness restated as built 2026-11-03 (prompt 75b): the worst-case rule is exact at any count while some layout of the count detects every unit some candidate reaches, and otherwise the layout is the mean rule's. | Integration test: `tests/test_sensor_evaluation.py` (ADR-015 step 4: the door, the breach and the dust release on 80x30, the units from the run files alone, the file's four and the searched four scored over the same units and ranked, the searched no worse under each rule, the free optimum bounding the mountable); the rules, the search against brute force and the candidates on planted maps and a small mesh in `tests/test_placement.py` |
| REQ-A06 | The alert monitor shall read concentration fields but never modify them. | Separation of concerns. Monitoring is observation, not intervention. | Architecture review; VAL-009's tests (`tests/test_alert_latency.py`: the fields not writeable and bitwise unchanged across every update of a run) |
| REQ-A07 | The placement module shall report, for a layout, each all-clear unit's layout clear time, the room's clear time with the cell that sets it, and the premature interval between them, frame-resolved with the frame spacing stated. | Added 2026-11-10 (Alex, the Phase 5 gate): a layout placed for detection can declare the room clean while contamination remains elsewhere, by up to about a minute on the product grid (the gate report's table C2). The search half of the gate report's proposal (a stated number of all-clear sensors added to the detection layout) was not adopted: its score counts only clearing early, so a cell that never clears scores perfectly, and the all-clear sensor's position is carried open (ADR-015 D). | `tests/test_placement.py`: TestClearTimes, TestClearScore and TestClearUnitsFromRuns (the per-cell clear times, the layout's and the room's clear times, the premature interval and the area fraction, read from run files, and, since prompt 81b, a run file whose frames put a channel at its limit by the sum alone, so that `clear_units` reading each class as its own channel fails) |

### 2.5 Visualization Requirements

| ID | Requirement | Rationale | Verified By |
|----|-------------|-----------|-------------|
| REQ-V01 | The system shall produce animated visualizations of contamination evolution over time for each scenario. | Primary portfolio deliverable. Visual demonstration of physics and system behavior. | Manual review |
| REQ-V02 | Visualizations shall show one particle size channel in the air, and shall compare the smallest and largest size classes by the share that deposits on surfaces. | Amended 2026-12-10 (Alex). The earlier text asked for the sizes' different spatial patterns in the air; measured on the five product runs, the 0.1 and 5 um fields differ there by a few percent in the release events and by up to about 20% in the clean-out's trapped pocket, since the air carries both, and by two to three orders of magnitude in what deposits. | Manual review: `docs/reports/phase7_visualize.md` (prompt 109; the videos show the 0.5 um channel) and `docs/reports/phase7_deposition.png` (the deposited shares from the run files' last budgets) |
| REQ-V03 | Visualizations shall overlay the configured and the searched sensor layouts, with status indicators that change state when the channel shown reaches its threshold. | Connects the physics simulation to the monitoring system visually. Amended 2026-12-10 (Alex): the configured sensors detect none of the four release events, so they alone would never change state there. | Manual review: `docs/reports/phase7_visualize.md` (prompt 109); `tests/test_visualize.py` (a sensor on at or above the channel's limit, read as the channel's sum) |

### 2.6 Numerical Requirements

| ID | Requirement | Rationale | Verified By |
|----|-------------|-----------|-------------|
| REQ-N01 | The simulation shall enforce the CFL condition for numerical stability at every timestep. | Explicit advection schemes are conditionally stable. Violating CFL produces divergent solutions. | Unit test (tests/test_solver_transport.py: stable_dt, and a step above it refused) |
| REQ-N02 | The solution shall demonstrate grid convergence at the expected order of accuracy when the grid is refined. | Confirms numerical accuracy. Second-order scheme should reduce error by 4x when grid spacing is halved. | VAL-008 |
| REQ-N03 | The compiled core (C++, and CUDA at its step) shall reproduce the NumPy reference at two levels. (1) Each building block of ADR-017 section C, given identical inputs, shall match the reference's output to 1e-12 relative to the output's largest magnitude (for a sum, the sum of its terms' magnitudes; for a pseudo-inverse, its condition on the operator's range times n eps, against an extended-precision referee), or bit for bit where the core copies the reference's order of operations; an iterative block is compared for the reference's iteration count, and the count of stop tests that differ is reported apart; a chain of blocks is judged block by block, each given the same inputs, and the chain's own differences are reported and judged at level 2 (amended 2026-11-25, Alex). (2) A whole run shall agree with the reference's on the benchmark scenarios within the noise band of ADR-017 section H: every decision output (detection latencies, clear times, the layouts' ranking, the budget's verdict against REQ-T05) and every field within the band's limits, read in its three tiers. Where single precision is used, (2) applies unchanged. *Restated 2026-11-16 (ADR-017 section I, accepted by Alex); the text of 2026-04-15 asked the CUDA inner loop for results identical to the reference, a maximum absolute difference below 1e-10 on every output array.* | Verifies the Python-to-compiled interface is not introducing bugs through memory layout, dtype, or indexing errors (level 1), and that the port changes no result the system reports by more than the system's own error noise, measured (level 2; `docs/reports/phase6_design.md`, section 2). The 2026-04-15 text's 1e-10 absolute on every array cannot hold for a whole run: a stop that reads a reduction (ADR-013 C, ADR-016) can end one iteration apart between two correct implementations, and an absolute limit means nothing across fields whose scales differ by ten decades. A sum's rounding scales with its terms' magnitudes, not its result, so a cancelling sum such as ADR-016's leftover is compared on that scale (ADR-017 G). | Planned: tests/test_core_parity.py (level 1, Phase 6 steps 2 to 5); the Phase 6 end-to-end benchmark (level 2, step 6). Now: tests/test_core_parity.py for `reduce.pairwise_sum` (level 1, bitwise, Phase 6 step 1, prompt 86), for step 2's blocks, the grid and the explicit flux (bitwise, prompt 87) and `implicit_step` (Jacobi bitwise; CG for the reference's count, the differing counts recorded, prompt 88); level 2 by `scripts/compare_runs.py` on the five product scenarios on 80x30 (prompt 96) and on 320x120 with the probe's two 160x60 runs (prompts 97 and 97b, `docs/reports/phase6_end_to_end.md`): every decision, every flow stop and every field in ADR-017 H's first tier on all seven pairs, the limits unchanged on 320x120 and resting there on ten times one flipped Jacobi stop's measured effect (Alex, 2026-11-27, ADR-017 H), the class fields on 320x120 read against the probe's spread and the flow fields and sensor channels against the 320x120 spread, the comparator refusing a band whose spread exceeds its limit (Alex, 2026-11-28); level 2 met (Phase 6 step 6) |
| REQ-N04 | Accuracy in time of the transient flow solve: under step halving on a fixed grid, the time-accurate flow solve shall show the order of accuracy of its time scheme, second for BDF2 and first for its implicit Euler control. | The cylinder's shedding period (VAL-022) is scored to 5%, and a time error that damps or shifts the oscillation would pass for a spatial one; the order measured alone, where the grid is fixed, separates them. Added 2026-10-18 (the orchestrator, prompt 68), replacing the trace of VAL-023 under REQ-N02 that prompt 67b used as the nearest requirement. | VAL-023 (tests/test_time_order.py) |

---

## 3. Module Dependency Map

This section defines which modules depend on which. When a PR modifies a module, the code reviewer checks that downstream modules are still compatible.

### 3.1 Dependency Graph

Generated from the import statements in `src/` by `scripts/gen_system_map.py`. Regenerate with `python scripts/gen_system_map.py`; CI runs it with `--check` and fails a PR that changes `src/` without regenerating.

<!-- BEGIN GENERATED: dsm -->
```
                         boundary_concentration  boundary_registry  boundary_staggered  boundary_vents  config  constants  core_backend  decision_reference  device_lock  forces  io_manager  march_records  mesh  momentum  monitor  multigrid  particles  placement  pressure  release_batch  scalar_scheme  scenarios  solver_staggered  solver_transport  staggered  stopping  time_integration  turbulence
boundary_concentration             .                     X                  .                 X           X         .           .                .                .         .         .             .         X       .         .         .          X          .         .            .              .            .             .                 .              X         .             .              .
boundary_registry                  .                     .                  .                 .           X         .           .                .                .         .         .             .         .       .         .         .          .          .         .            .              .            .             .                 .              .         .             .              .
boundary_staggered                 .                     X                  .                 X           X         .           .                .                .         .         .             .         X       .         .         .          .          .         .            .              .            .             .                 .              X         .             .              .
boundary_vents                     .                     X                  .                 .           X         .           .                .                .         .         .             .         X       .         .         .          .          .         .            .              .            .             .                 .              X         .             .              .
config                             .                     .                  .                 .           .         .           .                .                .         .         .             .         .       .         .         .          .          .         .            .              .            .             .                 .              .         .             .              .
constants                          .                     .                  .                 .           .         .           .                .                .         .         .             .         .       .         .         .          .          .         .            .              .            .             .                 .              .         .             .              .
core_backend                       X                     X                  X                 .           X         .           .                .                .         .         X             X         X       .         X         X          X          .         X            .              .            X             X                 X              X         X             .              X
decision_reference                 .                     .                  .                 .           .         .           .                .                .         .         .             .         .       .         .         .          .          .         .            .              .            .             .                 .              .         .             .              .
device_lock                        .                     .                  .                 .           .         .           .                .                .         .         .             .         .       .         .         .          .          .         .            .              .            .             .                 .              .         .             .              .
forces                             .                     .                  .                 .           X         .           .                .                .         .         .             .         X       .         .         .          .          .         .            .              .            .             .                 .              .         .             .              .
io_manager                         .                     .                  .                 .           .         .           .                .                .         .         .             .         .       .         .         .          .          .         .            .              .            .             X                 X              .         .             .              .
march_records                      .                     .                  .                 .           .         .           .                .                .         .         .             .         .       .         X         .          .          .         .            .              .            .             .                 X              .         .             .              .
mesh                               .                     .                  .                 .           X         .           .                .                .         .         .             .         .       .         .         .          .          .         .            .              .            .             .                 .              .         .             .              .
momentum                           .                     .                  X                 .           X         .           .                .                .         .         .             .         X       .         .         .          .          .         .            .              .            .             .                 .              X         .             .              .
monitor                            .                     .                  .                 .           X         .           .                .                .         .         X             .         X       .         .         .          .          .         .            .              .            .             .                 .              .         .             .              .
multigrid                          .                     .                  .                 .           .         .           .                .                .         .         .             .         .       .         .         .          .          .         .            .              .            .             .                 .              .         .             .              .
particles                          .                     .                  .                 .           X         X           .                .                .         .         .             .         .       .         .         .          .          .         .            .              .            .             .                 .              .         .             .              .
placement                          .                     X                  .                 .           X         .           .                .                .         .         X             .         X       .         X         .          .          .         .            .              .            X             .                 .              X         .             .              .
pressure                           .                     .                  X                 .           X         .           .                .                .         .         .             .         X       X         .         X          .          .         .            .              .            .             .                 .              X         .             .              .
release_batch                      .                     .                  .                 .           X         .           .                .                .         .         .             .         X       .         X         .          .          X         .            .              .            X             .                 .              .         .             .              .
scalar_scheme                      .                     .                  .                 .           .         .           .                .                .         .         .             .         X       X         .         .          .          .         .            .              .            .             .                 .              .         .             .              .
scenarios                          X                     X                  .                 X           X         .           .                .                .         .         .             .         X       .         .         .          X          .         .            .              .            .             .                 .              .         .             .              .
solver_staggered                   .                     .                  X                 .           X         .           .                .                .         .         .             .         X       X         .         .          .          .         X            .              .            .             .                 .              X         X             .              X
solver_transport                   X                     .                  .                 .           X         .           .                .                .         .         .             .         X       .         .         .          X          .         .            .              X            .             .                 .              X         .             .              .
staggered                          .                     .                  .                 .           X         .           .                .                .         .         .             .         X       .         .         .          .          .         .            .              .            .             .                 .              .         .             .              .
stopping                           .                     .                  .                 .           .         .           .                .                .         .         .             .         .       .         .         .          .          .         .            .              .            .             .                 .              .         .             .              .
time_integration                   .                     .                  X                 .           X         .           X                .                .         X         X             X         X       .         X         .          X          .         .            .              .            X             X                 X              X         .             .              .
turbulence                         .                     X                  X                 X           X         .           .                .                .         .         .             .         X       .         .         .          .          .         .            .              X            .             .                 .              X         .             .              .
```

Rows import columns. Edges, 111 total:

```
boundary_concentration -> boundary_registry, boundary_vents, config, mesh, particles, staggered
boundary_registry      -> config
boundary_staggered     -> boundary_registry, boundary_vents, config, mesh, staggered
boundary_vents         -> boundary_registry, config, mesh, staggered
core_backend           -> boundary_concentration, boundary_registry, boundary_staggered, config, io_manager, march_records, mesh, monitor, multigrid, particles, pressure, scenarios, solver_staggered, solver_transport, staggered, stopping, turbulence
forces                 -> config, mesh
io_manager             -> solver_staggered, solver_transport
march_records          -> monitor, solver_transport
mesh                   -> config
momentum               -> boundary_staggered, config, mesh, staggered
monitor                -> config, io_manager, mesh
particles              -> config, constants
placement              -> boundary_registry, config, io_manager, mesh, monitor, scenarios, staggered
pressure               -> boundary_staggered, config, mesh, momentum, multigrid, staggered
release_batch          -> config, mesh, monitor, placement, scenarios
scalar_scheme          -> mesh, momentum
scenarios              -> boundary_concentration, boundary_registry, boundary_vents, config, mesh, particles
solver_staggered       -> boundary_staggered, config, mesh, momentum, pressure, staggered, stopping, turbulence
solver_transport       -> boundary_concentration, config, mesh, particles, scalar_scheme, staggered
staggered              -> config, mesh
time_integration       -> boundary_staggered, config, core_backend, forces, io_manager, march_records, mesh, monitor, particles, scenarios, solver_staggered, solver_transport, staggered
turbulence             -> boundary_registry, boundary_staggered, boundary_vents, config, mesh, scalar_scheme, staggered
```

Cycles of any length: **none**. Checked by depth-first search over the whole graph, not by looking for mutual pairs. A three-module cycle is the one that actually happens and a pair check answers 'none' in its presence.

This matrix is generated from the import statements in `src/` and describes the modules that exist today. Section 3.2 (cascade rules) is hand-authored and stays that way: the generator owns what the structure is, and the cascade rules are a human judgment about what follows from it.
<!-- END GENERATED: dsm -->

### 3.2 Cascade Rules

When a PR modifies a module, the reviewer verifies impact on downstream modules. Read this table as: "If you change X, check Y."

| Modified Module | Check These Downstream Modules | What to Check |
|-----------------|-------------------------------|---------------|
| config.py | boundary_concentration, boundary_registry, boundary_staggered, boundary_vents, mesh, momentum, particles, pressure, scenarios, solver_staggered, solver_transport, staggered, time_integration, turbulence; monitor (built at ADR-015 step 2: sensors, class_thresholds, the iso_class form); scripts/visual_frames.py (Phase 7, prompt 109: channel_classes, class_thresholds, particle_sizes, sensors, obstacles, boundaries and the scenario's events, read from a run file's recorded mapping) | New/changed/removed config fields are handled by all consumers. No module accesses a field that no longer exists. No module ignores a new field it should use. The optional transport block (SimConfig.transport, a TransportSpec of cfl_number, advection_scheme, max_diffusion_iter, diffusion_tol, conservation_limit, leftover_share and the optional turbulent_schmidt, None when absent) is read by solver_transport, with solver.t_end as the horizon of the leftover's share (ADR-016), which refuses a configuration without it, and refuses an eddy viscosity field when turbulent_schmidt is absent; the optional turbulence block (SimConfig.turbulence, a TurbulenceSpec, None when absent) by turbulence, which refuses a configuration without it and advects k and eps with its advection_scheme (upwind when absent, prompt 48; the transport block's key of the same name and its umist default are separate), and by solver_staggered, which runs the coupled solve with it (ECR-002 step 6); the segment keys (concentration, hepa_filtered, deposition_surface, each allowed on one segment type) by boundary_concentration (ADR-011 E and I); output_interval becomes FieldHistory's interval. pressure_rtol, max_pressure_iter and the optional pressure_preconditioner (multigrid when absent since prompt 54, jacobi on request) are read by pressure (ECR-003 step 1); momentum_sweeps by momentum (ECR-002 step 4); checkpoint_interval by solver_staggered (the periodic steady checkpoint) and by time_integration's march (ADR-014 D, steps 3 and 4); scenario.hold_time and merged_mapping() by time_integration (prompt 64); pressure_tol is refused at load, so no module can read it. SOLVER_KEYS is the one ordered list of solver keys and scripts/benchmark.py records every row's params from it, so a key added here is in every row (GitHub issue 38). CFL_NUMBER_BOUND, PRESSURE_RTOL_BOUNDS, PRESSURE_PRECONDITIONERS (PRESSURE_JACOBI, MULTIGRID), the scheme names and the deposition surface names are this module's constants and consumers import them. The boundary type `fixed_flow_outlet` (ECR-002 step 3, ADR-012 D as amended 2026-10-08) is read by boundary_registry (`condition_of`, `fixed_flow_condition`) and boundary_staggered (the resolved velocities); a configuration with no pressure_outlet needs at least one fixed-flow outlet that states no velocity or stated flows that balance the inflow (ADR-014 J's closed box), and one with a pressure_outlet needs every fixed-flow outlet to state its velocity, both refused at load, as is a fixed-flow outlet in a file with no velocity_inlet, a `velocity` on a pressure_outlet and a blank `velocity` on a fixed_flow_outlet. The scenario section (ADR-014 B, step 1): SimConfig.scenario, a ScenarioSpec or None, read by scenarios; its times(), active(t) and mapping(events) are the one derivation of an interval's configuration, so the loader's validation of every interval and the manager's intervals cannot disagree; an empty replacement removes a segment; merge_mappings is decision 7's rule (mappings merge, lists replace whole). The placement section (ADR-015 D, step 4): SimConfig.placement, a PlacementSpec or None; MOUNT_SURFACES, PLACEMENT_RULES, WORST_CASE and MEAN are this module's and placement imports them, so a surface or rule added here is one placement must handle; time_integration's FLOW_FREE_SECTIONS lists the section, so a flow state kept under one placement is reused under another, and io_manager's RESTART_EXCLUDED_SECTIONS lists it, so a run file written without the section, or under other values, restarts under the product configuration (prompt 75b). solver.backend (prompt 96, ADR-017 E): `reference`, the default, `core`, or (prompt 99, ADR-018 J) `cuda`, the core's run with the stages ported to the device so far on it (`core_backend.DEVICE_STAGES`, none yet, so a cuda run is the core's run bit for bit) and refused where a solver or march is built when `_cfdcore` was built without `CFD_CORE_CUDA` or finds no device (`check_core_module(backend)` reads `_cfdcore.cuda_device()`), its run file recording the stages and its restart hash covering them; the last key of SOLVER_KEYS, so every harness row records it (`params.backend`, schema 3); `check_backend` refuses `core` and `cuda` at load with a transient section (ADR-017 F); the module `_cfdcore` is looked for where a core solver or march is built (`check_core_module`, called by `core_backend.require_core` and by `validation.cases.with_backend`), not at load, so placement, the comparator and the reports read a core run's file where the core is not built (prompt 96b); `SimConfig.with_backend` is the copy that names the backend in its mapping and in a scenario's merged base, so a run of it records the backend, builds every flow solve on it and is refused a restart on the other; time_integration (`_run_state`, `_Run._solve`) and scripts/benchmark.py read it through `core_backend.steady_solver`; it is in the restart hash (not in RESTART_EXCLUDED_KEYS) and in `flow_inputs` (not in FLOW_FREE_SOLVER_KEYS), so a run neither continues on nor copies a flow state from the other backend; an explicit `reference` differs from an absent key in both, as every optional key's default does. |
| constants.py | particles | Constant names and SI values unchanged; no module defines its own copy (REQ-C04). |
| mesh.py | boundary_staggered, momentum, pressure, scalar_scheme, scenarios, solver_staggered, staggered, solver_transport, turbulence; monitor (built at ADR-015 step 2: x, y and cell_type for sensor_cells); scripts/visual_frames.py (Phase 7, prompt 109: x, y, dx_cell, dy_cell and cell_type) | Grid dimensions, cell arrays, and coordinate arrays are consumed correctly. Shape assumptions still hold. Centers stay face midpoints; staggered averaging depends on it. solver_transport and turbulence read dx_face and dy_face for the diffusive flux on a stretched mesh and cell_type for which cells hold a scalar; scalar_scheme reads the node and face coordinates for its axes; turbulence reads the face coordinates for the corner derivatives. obstacle_mask is the one rule that puts an obstacle on the mesh: cell_type reads it, and the vents' faces (staggered.obstacle_face_inputs) are the faces of the cells it returns, so a change to the rule moves both together (ADR-014 J). Since ADR-014 step 6b: an axis with breakpoints takes the loader's faces as they are (config.breakpoint_faces), never the uniform path, so its centres are midpoints; every mesh without breakpoints takes its old path, bitwise. |
| staggered.py | solver_staggered, boundary_staggered, boundary_concentration, boundary_vents, momentum, pressure, solver_transport, turbulence; the compiled core's binding (`set_interval` reads a drift's `u` and `v`); tests/test_constancy.py, tests/test_conservation.py | Face array shapes and the face-to-center averaging contract unchanged. FaceVelocities (ADR-011 A, REQ-S13) is the transport solver's and the k-epsilon model's input type, so its field names, shapes and read-only owning float64 copies are part of that contract and the layout module is no longer internal to the velocity solver alone. edge_cells and edge_cell_inputs are where both boundary layers read which cells sit behind an edge's faces and which are SOLID; a change there moves both layers together, which the agreement test cannot see, so tests/test_staggered.py::TestEdgeCells checks them directly. obstacle_face_inputs is the same for the equipment vents (ADR-014 J): every vent layer reads a vent's faces through it, by way of boundary_vents.vent_runs, so its index order and its corner rule move the velocity, turbulence and concentration layers together. |
| boundary_registry.py | boundary_staggered, boundary_concentration, boundary_vents, scenarios, turbulence | Coverage rule (same edge, inclusive range, first match in configuration order, wall by default, SOLID cells walls) and the prescribed-velocity decomposition unchanged. A fixed_flow_outlet carries its stated velocity outward, or zero when it states none; the share of a segment that states none is the velocity layer's to resolve (fixed_flow_condition), so a layer reading `condition_of` alone sees zero for it. coverage_along is the one derivation of which faces a segment covers; both layers call it on staggered.edge_cell_inputs, and tests/test_boundary_concentration.py checks they agree on every committed configuration and on two with an obstacle on an edge under an inlet. A change here moves both layers. coverage_on is the vents' counterpart (ADR-014 J), read through boundary_vents.vent_runs by the velocity, turbulence and concentration layers; a vent's condition is condition_of on ROOM_EDGE_OF_FACE, this module's table since ADR-014 step 2 (staggered.py's before), so the sign of a vent's velocity follows that table. |
| boundary_staggered.py | momentum, pressure, solver_staggered, turbulence | Normal imposition writes domain faces only. Tangential data shape [n+1], outlet data shape [n], wall_distance semantics and the inward flux sign unchanged. A fixed-flow outlet face is Dirichlet in both components (its resolved outward velocity, tangential zero), is not a pressure outlet and not inlet flux, and does not enter get_max_boundary_velocity; a domain whose only outlets are fixed-flow reports has_pressure_outlet False, which is what engages the corrector's pin (ECR-002 step 3). wall_faces (ECR-002 step 6) marks a wall where the normal velocity is zero and the face is not an outlet, per edge cell and per corner; turbulence's wall functions read it. The vents (ADR-014 J): apply_normal_velocity also writes interior entries, every vent face, which momentum must keep rather than predict as zero; the inlet flux sums, the remainder rule and get_max_boundary_velocity count the vents, so the reference velocity, the corrector's flux_scale and the stopping rule's velocity scale move when a configuration gains one; vent_runs() and vent_faces() are the vent data momentum and turbulence read, built from boundary_vents. A configuration without vents is bitwise unchanged. |
| boundary_vents.py | boundary_staggered, boundary_concentration, scenarios, turbulence | ADR-014 J's vent faces, moved here from boundary_staggered at ADR-014 step 2 (review 61 S2) so the concentration layer reads them without importing the velocity layer. vent_runs is the one derivation of a vent's faces (staggered.obstacle_face_inputs for the faces, the registry's coverage_on for which vent covers each) and VentRun's fields, order and read-only arrays are what the three layers share, so a change here moves the velocity, turbulence and concentration layers together; vent_face_masks' four masks keep their shapes. The refusals (a vent that covers no face; a recirculating pair whose flows differ on the faces by more than MESH_BALANCE_TOLERANCE) stay here. A configuration without vents gets no runs and all-False masks. |
| boundary_concentration.py | solver_transport; the compiled core's binding (`set_interval` reads a class's ConcentrationFaces and Recirculation fields by name); scenarios (conditions_for builds one per interval) | ConcentrationFaces array names, shapes and dtypes (face-shaped, read-only; float64 inflow and deposition, int32 surface codes, bool settling_v), the surface codes SURFACE_NONE 0, SURFACE_FLOOR 1, SURFACE_CEILING 2, SURFACE_WALL 3 the budget books deposition to, the settling_v mask (there is no settling_u; settling acts in -y), and the derivation of each condition from the registry's velocity type with the segment keys concentration, hepa_filtered and deposition_surface unchanged (ADR-011 E). |
| momentum.py | pressure, solver_staggered, scalar_scheme; core/ (`momentum`, step 4a, a copy of its arithmetic) with tests/test_core_momentum.py | MomentumPrediction shapes and the meaning of a_p_u and a_p_v (un-relaxed diagonal, positive exactly at the unknown faces) unchanged; boundary entries of u and v read as given and never written. predict's two optional arguments (ECR-002 step 4): with mu_eff and wall_mu None the coefficients are bitwise the scalar path's, and solver_staggered passes mu_eff only when given an eddy_viscosity; the obstacle wall stencil changes coefficients only beside SOLID cells, which no validated case has. The transient argument (ADR-014 step 6a): with transient None the prediction is bitwise the steady path's, which every steady solve takes (the hashes of record); with it, a_p_u and a_p_v carry w_0 rho V / dt, so the corrector's d = A / a_p carries the time derivative and solve_transient needs nothing else from pressure. scalar_scheme reads quick_face_values only, for the transport solver: its signature, the `left` index of the low-side node of each face, the `positive` flow mask, the far node one past the upstream node (or one past the downstream node where that does not exist) and the caller placing the boundary value at its physical location as the end node; a change to any of these changes the transport face value. |
| turbulence.py | solver_staggered (the coupled solve, ECR-002 step 6); core/ (`turbulence` and `walls`, step 5a, a copy of its arithmetic) with tests/test_core_turbulence.py; tests/test_turbulence.py, tests/test_decaying_turbulence.py, tests/test_wall_functions.py, tests/test_coupled_solve.py, tests/test_turbulent_channel.py | TurbulenceState's fields (k, eps and the kinematic nu_t, [ny, nx], read-only, SOLID zero) and the positivity promise: step raises PositivityError unless k and eps are positive and finite at every non-SOLID cell. TurbulenceConditions' fields, shapes and dtypes, built by the caller every step (step 6 builds them from the wall functions, the inlet keys and the staggered boundary layer's tangential values); a wall cell needs its eps held and its production given together, its eps following k, or k runs away beside a shear (prompt 35). step's two kinds of dt: None the per-cell pseudo-time step, capped, an error on a field at rest; a float one true-time step, refused above the stable step. VARIANTS' values are the sourced ones (results/builder35/constants.md); a change to one passes every test but tests/test_turbulence.py::TestConstants. TurbulenceBoundary (step 6): wall_viscosity returns wall_mu's layout, mu_w on wall_faces and the caller's values elsewhere; conditions builds a TurbulenceConditions from a state and corrected faces; initial_values is the solve's start. KAPPA, E_WALL and Y_STAR_FLOOR are module constants that tests/couette_reference.py copies and tests/test_turbulent_channel.py checks. |
| scalar_scheme.py | solver_transport, turbulence; tests/test_scalar_scheme.py and, through solver_transport, the transport gate tests (tests/test_advection.py and tests/test_smith_hutton.py plant their unlimited-face control on scalar_scheme.limited_face_values) | The transport gate's bits: implicit_step sums the diagonal west, east, south, north, then the sink, and the caller forms each face conductance before the call; a change of either order changes the gate's results without failing a test (prompt 35's hash control, results/builder35/). limited_face_values' clamp and its c_c guard on a zero downstream difference; advective_flux's boundary nodes (the inflow value where the flux enters, the adjacent cell otherwise) and its reading of a far node in a SOLID cell as the upstream value; implicit_step's non-negative result for non-negative input at any step, scalar or per cell, and its held mask (None the unheld path, bitwise; a held cell exactly its C*), which turbulence uses for the wall cells' eps; implicit_step's leftover_bound (ADR-016): absent, the stop is the max-norm one alone, bit for bit, which turbulence relies on (its k and eps solves pass none and read no leftover), and the clause and the order the leftover is formed in are what the transport solver's per-step share binds, so a change of either changes every transport field on a step the share holds; ImplicitResult.leftover, which the transport solver books, and a bool bound refused as a TypeError. The method each caller names (prompt 51): the transport solver JACOBI, whose iterates keep a concentration's sign down to zero; turbulence CONJUGATE_GRADIENT, whose fallback to Jacobi from C* on the cap or a non-positive value keeps the result's sign; ImplicitResult's field names, which the model's last_iterations and last_fallbacks and the probes' traces read. |
| pressure.py | solver_staggered; core/ (`pressure`, step 4b, a copy of its arithmetic) with tests/test_core_pressure.py; scripts/benchmark.py and tests/test_constancy.py (coefficients, mass_imbalance); tests/test_turbulence.py (mass_imbalance); scripts/stopping_probe.py and scripts/val001_order.py (PRESSURE_SOLVER_VERSION); scripts/benchmark.py, scripts/view_field.py and scripts/self_convergence.py (STAGGERED_METHOD) | PressureCorrection shapes, the right-hand side formed directly from face velocities with no compatibility correction, outlet faces corrected against p' = 0 with the nearest interior diagonal, closed-domain projection before the solve and pin at the first FLUID cell after it, the iteration count and reached_cap reported, flux_scale formed here and read by the solver. The stop: pressure_rtol on the relative residual, RESIDUAL_FLOOR times flux_scale, the true residual confirmed at exit, max_pressure_iter the cap. A change to the solve that moves saved fields beyond rounding raises PRESSURE_SOLVER_VERSION, which scripts/stopping_probe.py stores with every saved solve (each reader of a saved truth goes through solve_truth, which checks it) and scripts/val001_order.py puts in its reuse key, and which selects STAGGERED_METHOD from STAGGERED_METHODS, the method label (staggered-mgcg at version 3) the harness, the viewer and scripts/self_convergence.py import and carry in rows and file names, the harness also running a case under the diagonal as staggered-cg, which sets the preconditioner the label names; a version with no label of its own fails at import, so no saved field or row of one solver is reused as another's. |
| multigrid.py | pressure (multigrid_preconditioner); core/ (`multigrid` and `dense`, step 4b, a copy of its arithmetic) with tests/test_core_pressure.py; tests/test_multigrid.py; docs/reports/probe53/ | Multigrid(coefficients, apply) and cycle(r) unchanged in shape; the coarse operators stay the exact Galerkin product of piecewise-constant 2x2 aggregation, so a closed domain's constant null space and SOLID rows reach every level; the cycle stays symmetric (the same weighted Jacobi sweep and count before and after) and positive on the range, as CG requires, and zero at cells with no equation. SMOOTHING_SWEEPS, SMOOTHER_FACTOR and COARSEST_CELLS change the iteration counts and times of every multigrid correction; a change to them repeats prompt 53's per-correction measurement and moves every laminar hash. Under the default key this runs in every pressure correction, so every field, the laminar hashes included, depends on it; under `jacobi` nothing here runs. |
| solver_staggered.py | face_velocities is the transport solver's input, read by tests/test_constancy.py and tests/test_conservation.py (no import: solver_transport takes a FaceVelocities); time_integration (built at ADR-014 step 4: solve_steady with initial= and resume=, flow_state, steady_checkpoint, stage_seconds, residual_history, last_mass_imbalance, pressure_cap_hits); scripts/benchmark.py, scripts/view_field.py, scripts/stopping_probe.py, scripts/val001_order.py, scripts/self_convergence.py | The public shape: cell-centered [ny, nx] float64 contiguous returns, the IterationState callback once per outer iteration with cell-centered fields and the corrector's iteration count, last_pressure_iterations, pressure_cap_hits and stage_seconds reset per solve, reference_velocity F_ref / (rho h). Under the default velocity_step rule the stop is the residual below convergence_tol, the definition every stored velocity-step row was taken under, so outer iteration counts compare with them, except that since 2026-10-06 an outer iteration whose correction reached max_pressure_iter cannot stop the solve (ADR-013 B); residual_history keeps that definition under both rules. The harness records pressure_cap_hits in every row. converged and stop_reason are set by every solve and reset at its start; the harness records them, with velocity_step_below_tol stored as residual_below_tol, the label every stored velocity-step row carries. face_velocities is None before the first solve and set at the end of every solve, converged or not (REQ-S13). Since ADR-014 step 0 (prompt 60): flow_state and steady_checkpoint are set beside it; initial=None and resume=None are the solve from rest, bitwise (the hashes of record, REQ-S16), a warm start rebuilds nu_t from k and eps and restarts the rule, and a resume continues the checkpoint's solve bitwise, so time_integration and io_manager depend on both meanings staying apart. Since ADR-014 step 6a (prompt 67): solve_transient runs its own loop and touches no line of solve_steady; it leaves flow_state, face_velocities and last_mass_imbalance as a solve does, steady_checkpoint None and residual_history empty, and time_integration's tier-2 route (step 6b) reads its return, transient_steps and TransientStepError. Since step 6b: solve_transient(resume=TransientResume) continues a march bitwise; time_integration's tier 2 and its restart depend on it. |
| stopping.py | solver_staggered, scripts/stopping_probe.py, scripts/val001_order.py, scripts/benchmark.py, scripts/self_convergence.py | IterationState's fields, which the solver hands its on_iteration callback and the harness reads, unchanged in position; the count field is pressure_iterations since 2026-10-06 (pressure_sweeps before), and pressure_products, added last the same day, both read by name in scripts/benchmark.py's WorkCounter, which counts the work in products. update(step, imbalance) answers converged only when the estimate, the worst imbalance, the absolute sum over flux_scale and the absolute signed sum are all below their tolerances; the imbalance callable, which returns an ImbalanceSummary read by name from one evaluation, is not called until the estimate is met; no estimate (inf) while the window is short, a step in it is zero or not finite, or rho_hat is outside (0, 1). RATE_WINDOW stays a module constant. Since ECR-002 step 6 the version is the rule's (ErrorEstimateRule.version: RULE_VERSION_WITHOUT_E 3, RULE_VERSION_WITH_E 5, with viscosity_condition on), read through the solver (StaggeredSolver.rule_version, solver_staggered.rule_version(config)) by stopping_probe and val001_order, which store it with their saved solves, so that they solve again, and by the harness, which records it in every error_estimate row, so that its summary keeps the versions apart. update's viscosity_step is given exactly when the rule has a nu_scale. window() and restore() (ADR-014 step 0) carry the rate fits' steps, oldest first, so a restored rule's estimates and stops are its source's; the steady checkpoint of solver_staggered and io_manager stores them. |
| solver_transport.py | io_manager (MassBudget, DEPOSIT_SURFACES); time_integration (built at ADR-014 step 4: stable_dt, solve_timestep with sources and eddy_viscosity, restore_budgets, budget, MassBudget.in_domain); scripts/visual_frames.py (Phase 7, prompt 109: MassBudget's terms, read from the run file's budgets; the animation reads run files, not FieldHistory); tests/test_solver_transport.py, tests/test_diffusion.py, tests/test_advection.py, tests/test_constancy.py, tests/test_smith_hutton.py, tests/test_conservation.py, tests/test_sealed_box.py; src/core_backend.py (MassBudget, DEPOSIT_SURFACES and ConservationBreachError, which it makes of the compiled core's plain data; the compiled core's binding imports nothing from this module since prompt 90b); validation/transport_cases.py hands it stand-ins | solve_timestep takes FaceVelocities, not cell means, a sources rate array and the keyword-only eddy_viscosity field (nu_t per cell, m^2/s, None the laminar path bitwise; the face value is the distance-weighted harmonic mean, so a caller that hands another face rule changes the contract), and returns a new [ny, nx] float64 contiguous field with SOLID cells zero; stable_dt's definition, the sum of the two directional rates, infinite at rest; v_ext a FaceVelocities-shaped per-class drift on the interior faces, None read as zero (REQ-T06); MassBudget field names (initial, inflow, outflow, source, deposited by floor, ceiling, wall, obstacle, current, leftover; leftover None read from a run file written before ADR-016) and that only the solver writes them; ConservationBreachError, a RuntimeError the runner maps to exit 1 (scripts/run_scenario.py); solve_timestep step by step and restore_budgets whole from a checkpoint (ADR-014 step 3, which io_manager's run file round-trips); FieldHistory's record signature and npz keys (steps, times, C_<k>). The solver reads settling_velocity and diffusion_coeff of physics and faces_for of boundary and nothing else of either, so the validation cases hand it ScalarPhysics and FixedConditions (validation/transport_cases.py); a change to what it reads changes that contract. The vents (ADR-014 J, step 0b): ConcentrationFaces' vent_u and vent_v open faces of SOLID cells to the advection and the budget, and a recirculating discharge carries the flux-weighted mean of its intake's room cells in the field the step starts from, times its passed fraction; a configuration without vents runs the earlier lines bit for bit. DEPOSIT_SURFACES' names and order, which the compiled core's `transport::slot_names` copies and tests/test_core_parity.py pins. |
| particles.py | boundary_concentration, scenarios, solver_transport | Settling velocity, diffusion coefficient and deposition velocity interface unchanged. Return types, units and signs unchanged (settling positive downward, deposition non-negative; the floor value includes settling, which the solver must not add again, ADR-011 D). |
| scenarios.py | time_integration (built at ADR-014 step 4); scripts/visual_frames.py (Phase 7, prompt 109: ScenarioManager.intervals, each interval's span, fingerprint, events and loaded configuration); tests/test_scenarios.py | Built at ADR-014 step 2. intervals(), flow_states(), sources_at(t), conditions_for(interval), initial_fields() and n_flow_states unchanged in signature and meaning; an event's start and end are interval boundaries, active from its start and expired at its end. The fingerprint reads FLOW_KEYS only, over the segments in configuration order with contiguous pieces of one segment joined, so a transport-only event (TRANSPORT_KEYS) never adds a flow state; every BoundarySpec field is in exactly one of the two tuples, which tests/test_scenarios.py checks, so a new segment key must be classified before it loads. A state joined from pieces is the split state to the rounding of the inflow sums, not bitwise. sources_at returns solve_timestep's sources, one [ny, nx] rate per class, zero in SOLID cells. |
| monitor.py | time_integration (the march hook, alert_table, the arrival tracker, contaminating_events, the re-exported sensor_cells and SENSOR_FACE_RTOL); placement (contaminating_events, built at ADR-015 step 3); scripts/run_scenario.py (Alert in the summary); tests/test_monitor.py, tests/test_alert_latency.py, tests/test_time_integration.py; tests/test_core_march.py and src/core_backend.py (step 3b: `AlertMonitor`, `ArrivalTracker`, `COUNTING_STATE` and `channel_sums`, which the core's channels, arrival maps and march are compared with and whose state they hand over); scripts/visual_frames.py (Phase 7, prompt 109: sensor_cells, channel_sum, contaminating_events, carries_contamination) | Update and query interfaces unchanged: the at-or-above opening and the first-below closing, the alerts' order (closed then open, by step_on, class and the sensor's place), the state's names (distinct from the recovery tracker's, since both ride in one checkpoint mapping) and its columns; sensor_cells' face rule, which the clean-out's recovery outputs read through. Since step 3: `latencies` and `ArrivalTracker` keep one rule (the first reading at or after the onset at or above the threshold, an alert open at the onset counting as the onset, no cut at the next onset), so a change to either is a change to both, and REQ-A04's test pins that they agree; `contaminating_events` is the one list of which events carry contamination and when they start, read by the march and by placement's reader of older files; ArrivalRecord comes from io_manager. Since prompt 81 the alerts open and close on the channels' sums (`channel_readings`: each class and every larger one), so `Alert.size_class` and the table's column name the channel and `reading_on` and `peak` are the channel's sum, while `readings` stays each class's own; `ArrivalTracker` and `RecoveryTracker` take `channels` as a required keyword, and `ArrivalTracker.restore` refuses maps carried without `COUNTING_STATE`. Since prompt 107 `update_from_chunk` takes a march call's rows at once for the compiled march: it is `update_from_readings` row by row, bit for bit, the same refusals at the same row, so a change to `_advance` is a change to `_advance_chunk`. |
| core/ (ADR-017 A, replacing csolver/; built from Phase 6 step 1, prompt 86: CMake, the library cfdcore, GoogleTest by CTest, the nanobind module _cfdcore installed by `pip install --no-build-isolation ./core`; `reduce`, whose `pairwise_sum` is `np.sum` bit for bit on aligned, contiguous float64 arrays, and refuses an unaligned one with a `TypeError`; from step 2a, prompt 87: `layout` and `grid` (templates on the direction count, built at 1 and 2; the binding's `Grid2` copied from `Mesh`'s `x`, `xc`, `y`, `yc` and `cell_type` with the SOLID code handed in, and refusing faces or nodes that are not finite and strictly increasing along a direction with a `ValueError` naming it) and `scalar`'s explicit flux (`ScalarScheme2` holding the QUICK weights computed once, `quick_face_values`, `limited_face_values` and `advective_flux` per direction on the fields in their own [ny, nx] layout, bit for bit the reference's, with the output handed in); from step 2b, prompt 88: `scalar`'s implicit solve (`ImplicitScratch2` allocated once, `implicit_step` by Jacobi or CG with ADR-016's acceptance and the fallback to Jacobi from C*, the field into a handed-in `out`, the reference's refusals with its exception types; the Jacobi path bit for bit the reference's, the CG path at the reference's count and its field within 1e-12 at the configuration's tolerance (near rounding the counts can differ, and are reported, not asserted), its dot products `reduce.blocked_dot` with a block per row of the cell field, which refuses a block of zero and arrays of different lengths with a `std::invalid_argument`); from step 2c, prompt 89: `lanes` (a header: the block walk, the 64-bit masks and the bitwise selects the kernels are written with), `scalar`'s kernels restructured in that style with every value and its order unchanged, `reduce.block_dot` (one block's term of `blocked_dot`) and `grid`'s `solid_flags()`; the `out` of `implicit_step` and of `advective_flux` must overlap no input, which the binding already refuses; round 1, prompt 89b: the core builds for `-march=x86-64-v3`, the flux's limited QUICK face value is a block, `solid_flags()` returns the SOLID flags as 64-bit masks, and `lanes::masks_where_not` refuses flags of another length with a `std::invalid_argument`; from step 3a, prompt 90: `transport` (one class step: `solver<D>` holding the budgets, what an interval fixes computed once by `set_interval` and `set_step`, and `step` equal to `TransportSolver.solve_timestep` bit for bit in the field, the budget's ten terms and the step's records; the binding's `TransportSolver2` takes each class's `ConcentrationFaces`, raises the reference's `ValueError`, `TypeError` and `IndexError` with their messages, reads `dt` and `size_class` as the reference does at every entry point, hands each class's budget out as a dict of its ten terms by name and takes them back the same way, raises `_cfdcore.ConservationBreach` (carrying the class, the leftover, the particles supplied and the limit) where the reference raises `ConservationBreachError`, and imports nothing from `src`; the reference's `MassBudget` and `ConservationBreachError` are made of that data by `src/core_backend.py` (since prompt 96; before it by `src/core_backend.py`)), `reduce.buffered_sum` (NumPy's order for a sum over a strided slice, filled into its buffer by whole rows, at NumPy's default buffer size, `np.getbufsize()`, 8,192: a program that changes the size changes `np.sum`'s order and no longer equals the core's), and the implicit solve's refusal of a `held` of another length; round 1, prompt 90b: the binding returns plain data and reads `dt` and `size_class` as the reference does, and one core solver through several intervals and recirculating pairs on every kind of face of a SOLID cell are tested; from step 3b, prompt 91: `channels` (a channel's field, zero then each member's field added in turn as `monitor.channel_sum` adds them, the readings at the sensors' cells and the channels of the readings), `arrival` (`ArrivalTracker.update`'s maps with their state), `recovery` (`RecoveryTracker.update` and `held` with their state) and `march` (the run, `_cfdcore.March2`: the class fields, the transport solver, the maps and the recovery fields resident; `restore` sets the whole state, `interval` an interval's data and plan, `march(n)` steps at most n steps, every class in class order, then the readings, the channels, the maps, the means and the recovery, stopping at the interval's end, at the hold or before a step that breaches, and returns per step the step count, the time, every budget's ten terms, the readings and channels, the means, the sweeps and why it stopped; the fields, budgets, maps and recovery state on request; the free area formed as the reference forms it), bit for bit the reference over whole runs; the binding also exposes `channel_fields`, `sensor_channels`, `ArrivalMaps2` and `Recovery2`, and imports nothing from `src`); from step 4a, prompt 92: `momentum` (`predictor<D>`, written per direction (Alex, 2026-11-23; ADR-017 decision 4) and built at D = 1 and 2: what needs a pair of directions is held and formed per ordered pair of a component and a direction transverse to it; at 2 `predict` is `MomentumPredictor.predict` on the steady path and `stencil_viscosity` its namesake, bit for bit; the QUICK weights, the obstacle walls, the wall faces, the viscosity means' fractions and the scalar conductances computed once at construction; the binding's `MomentumPredictor2` is handed the mesh's widths, the edges' tangential conditions, the vent faces and the four keys, refuses one that is not finite and in its range or is a bool, returns u*, v* and the two un-relaxed diagonals as new arrays, raises the reference's refusals with their types and messages, and refuses a `transient` argument with a `NotImplementedError`, the transient prediction being tier 2's and the reference's); from step 4b, prompt 93: `multigrid` (`system<D>`, a diagonal and a coupling toward the high and the low neighbour along each direction; `hierarchy<D>`, the Galerkin levels of 2^D aggregation and one V-cycle), `dense` (the pseudo-inverse of the coarsest level's symmetric positive semi-definite matrix, one-sided Jacobi rotations on its Cholesky factor with NumPy's cutoff rule) and `pressure` (`corrector<D>`: the p' coefficients, the imbalance, the right-hand side, the conjugate gradients under either preconditioner, the correction), built at D = 1 and 2; every elementwise block and the closed domain's means (`reduce.pairwise_sum_at`) bit for bit the reference's, a V-cycle to 1e-12 and the pseudo-inverse, like NumPy's, within its condition's rounding of one in 60-digit decimals (`docs/reports/phase6_pressure.md`, section 4), a correction at the reference's iteration count with its fields to 1e-12, its dot products `reduce`'s with a block a row; the binding's `PressureCorrector2` is handed the mesh's widths, the four edges' outlet faces, the FLUID type's code, rho, alpha, the solve's numbers with the floor already formed from the flux scale, and the multigrid's constants, raises the reference's refusals with their types and messages (the components among them), and where the reference's own division raises `_cfdcore.PressureBreakdown`; `Multigrid2` and the functions beside it are the parity tests'; tests/test_three_directions.cpp instantiates `momentum`, `multigrid` and `pressure` at D = 3 in the tests alone); from step 5a, prompt 94: `elementary` (the C library's log and pow, called on one value at a time), `positions` (the positions in a layout), `turbulence` (`model<D>`: `KEpsilonModel.step` on the steady path and its parts, the corner gradients formed per ordered pair, the two solves `scalar`'s conjugate gradients with their fallback) and `walls` (`boundary<D>`: `TurbulenceBoundary`'s wall viscosity, conditions and initial values, with `log_law_floor`, `wall_viscosity` and `inflow_values`), built at D = 1 and 2 and at 3 in the tests alone; every elementwise block bit for bit the reference's where NumPy forms `np.log` and `x**3` with the C library, as it does with its AVX-512 loops off (Alex, 2026-11-25: the core's target is the Python reference at the x86-64-v3 level it builds for, NumPy with `NPY_DISABLE_CPU_FEATURES=X86_V4`; with those loops on, NumPy's `log` and cube differ from the C library's by one unit in the last place on some values, so the reference's own results depend on the processor, and the differences are measured, reported and judged at level 2; ADR-017 G), a step's two solves at the reference's counts with their fields to 1e-12 on the states a run produces (the 21,616 solves of 19 real solves, the 100 captured); on states planted over many decades, ill-conditioned, counts, fields and the fallback can differ (the report's T5, 72 solves; the tester's fuzz, eight one-sided fallbacks), which are reported, not asserted, and a whole solve is judged at level 2; the binding's `KEpsilon2` reads a state, faces and conditions by the attributes of `TurbulenceState`, `FaceVelocities` and `TurbulenceConditions`, raises the reference's refusals with their types and messages, refuses a true-time `dt` with a `NotImplementedError`, and raises `_cfdcore.PositivityFailure` where the reference raises `PositivityError`; `TurbulenceBoundary2` is handed the edges' wall cells, corners and tangential conditions, the vents' masks, the faces that admit air with their numbers and the exhausts' faces, and `KEpsilon2.advance` makes a step with the conditions of a boundary on the same grid, refusing the state, the faces and the conditions it forms as `step` does; the model's construction refuses a `tol` that is not finite and positive and a `max_iter` below one, as `SimConfig` does); from step 5b, prompt 95: `elementary`'s `exp` (Python's `math.exp`), `turbulence`'s `relax` (the eddy viscosity's relaxation) and `check_ranges`/`check_formed` (`_check_conditions`, moved there from the binding, which now maps their statuses to the reference's messages), `walls`' `outlets<D>` (`_extrapolate_outlets`), `stopping` (`rule`: `ErrorEstimateRule`'s conditions (a) to (e), its window oldest first, `restore` and the version, the window's length handed in as `RATE_WINDOW`; `summarise`, the imbalance summary; `viscosity_scale`, the median of nu_t over the FLUID cells by selection, NumPy's mean of the one or two middle values) and `flow` (`solver<D>`: `solve_steady`'s outer iteration with u, v, p, k, eps and the relaxed nu_t resident, in the reference's order of stages, laminar, under a fixed eddy viscosity or coupled; `run(first, records)` takes a chunk of outer iterations and returns each one's record, the stop or the failure the reference would raise there, and the stages' seconds; `cell_centres`, `largest_change` and `effective_viscosity` the blocks it adds), built at D = 2 and at 3 in the tests alone; every elementwise block, the max-norms, the median and the imbalance sums bit for bit the reference's, the rule's verdict too given the same estimate, and the estimate to rounding: its `x @ log(steps)` is `reduce`'s fixed blocks where the reference's is OpenBLAS's dot (`docs/reports/phase6_flow.md`); the binding's `StoppingRule2` refuses as `ErrorEstimateRule` refuses, and `Flow2` is built from the predictor, the corrector, the outlets and, coupled, the model and its boundary on one grid, with `flow_state`, `restore`, `solve_steady(max_outer, first)` (a dict of the stop, the records, the failure as its type's name and message, the stages' seconds), `flow_fields`, `window`, `rule_keys` and `rule_version`); from step 7's first pass, prompt 98: `CFD_CORE_CUDA` (OFF by default and in CI) adds `core/cuda/`, the library `cfdcore_cuda` (`cfdcore::cuda`: the device query and the elementwise operations the build's flags decide, built for sm_89 with `--fmad=false`, IEEE division and square root, no flush of subnormals and no fast math) and its GoogleTest program under the CTest label `cuda`, which skips with its reason where no device is found, or fails under `CFD_REQUIRE_CUDA=1`; no stage of the solver is on the device, and `_cfdcore` is built without CUDA; from step 7's second pass, prompt 99: `_cfdcore` is built with `CFD_CORE_CUDA` when the option is on (`scripts/build_core.sh` hands pip the same value and compiler), linking `cfdcore_cuda`, and answers `cuda_device()` (a dict: built, available, reason, name, major, minor; never throws), which `solver.backend: cuda` reads; built without, it answers built False; still no stage of the solver on the device; from step 7's third pass, prompt 100: `cfdcore_cuda` adds the run object (`cuda::device_run<D>` on `device_resources`: a stream, one arena carved at set-up, a pinned buffer, graph slots recorded on a key of device arrays and recorded again when it changes; `device_layout<D>`, `layout<D>`'s strides with shared `position` and `low_face`; a CUDA error a `status`, `out_of_memory` or `device_error` with the runtime's number, a caller's error `std::invalid_argument`), the reduction plans (`cuda::reduction_plan`: the pairwise sum, the blocked dot product, the norm and the max-norm, each the host's `reduce` bit for bit; `reduce::max_norm` added to the CPU core as the maximum's reference), the planted solve (`cuda::planted`, damped Jacobi recorded as a CUDA graph with a conditional while node, its stop read on the device; not a stage of the solver) and `cuda::limited_face_values`, which calls `scalar::limited_face_value`; `CFDCORE_SHARED` and `CFDCORE_BIT_CAST` (`lanes.hpp`) mark and serve the helpers both sides call and leave the CPU build's object code main's; the module's C++ files take the host flags through `cfdcore_cxx_flags`; 42 tests under the label `cuda` (30 in prompt 100, 12 more in round 1: the graph's key one array at a time, the stop at equality and on the cap's last sweep, three hundred runs' memory, `device_seconds`, the refusals, an exception inside a recording); no binding of the run object and no stage of the solver on the device yet ; from step 7's fourth pass, prompt 101: `cfdcore_cuda` adds the class step on the device (`cuda::transport::solver`, `core/cuda/include/cfdcore/cuda/transport.hpp`: `transport::solver<2>::step` bit for bit, each class's field resident; `set_interval` checks by the CPU core's `transport::solver::check` and computes the interval's quantities on the device; `step`, `steps` (a chunk, one wait), `budget_of`, `set_budgets`, `set_form` (`fused`, the default, `unfused` or `unrolled`), `set_unroll`, `nodes`, `read`; a refusal the CPU core's `transport::refusal`, a CUDA error a `cuda::status`), the sum batches (`sums.hpp`, several pairwise sums in two kernels), the run object's interval arena (`device_resources::reset_interval_arena`, `carve_interval`), and 28 `cuda` tests of the class step (`DeviceTransport.*`); the per-element expressions of the class step move to `scalar_cells.hpp` and `transport_cells.hpp`, shared by both sides; `transport::step_record` gains `leftover_sums` and `transport::solver` gains `check` and read-only accessors of what the grid fixes and of the last step's arrays; the module gains `DeviceTransportSolver2` (TransportSolver2's interface, with `load`, `field`, `advance`, `step_resident`, `timed_steps`, `form`, `unroll`, `nodes`, `recordings`) and `_cfdcore.DeviceError` under `CFD_CORE_CUDA`; `tests/test_core_cuda_transport.py` its parity module, marked `cuda`; from step 7's fifth pass, prompt 102: `cfdcore_cuda` adds the march on the device (`cuda::march::run`, `core/cuda/include/cfdcore/cuda/march.hpp`: `march::run<2>` bit for bit, the class fields, budgets, arrival maps and recovery fields resident from `restore` to the run's end; `interval`, `march` (a chunk of steps one graph launch, a while node over the steps with each step's solves a while node nested in it, a wait for the launch and its report and one for the rows copied once), `fields`, `budget_of`, `maps`, `recovery`, `last_records`, `set_shape`, `nodes`, `recordings`; the CPU core's refusals and messages, a CUDA error a `cuda::status`), the class step's classes-together form (`core/cuda/src/transport_internal.cuh`: every class in one launch per kernel, a class per grid row, the conditional nodes replaced by the class's words, each batch of sums over every class; the class step's kernel bodies shared by both forms, `transport::solver::create`'s `together` and `extra`, `own_state`, `host_solver`), `detail::graph_builder` in `run_internal.cuh`, and 13 `cuda` tests of the march (`DeviceMarch.*`, the planted room in `core/cuda/tests/planted_room.hpp`); the observation's per-cell and per-sensor expressions move to `march_cells.hpp`, shared by `channels`, `arrival`, `recovery` and the device; the module gains `DeviceMarch2` (March2's interface, with `chunk`, `shape`, `nodes`, `recordings`) under `CFD_CORE_CUDA`; `tests/test_core_cuda_march.py` its parity module, marked `cuda`| tests/test_core_parity.py (built, step 1); tests/test_core_march.py (step 3b); tests/test_core_momentum.py (step 4a); tests/test_core_pressure.py (step 4b); tests/test_core_turbulence.py (step 5a); tests/test_core_flow.py (step 5b); src/core_backend.py (since prompt 96, which moved src/core_backend.py and src/core_backend.py into it: the compiled core's plain data made into the reference's types; from step 3b also the march's: a `March2` from a configuration and mesh, its state from the reference's fields, budgets and trackers, an interval from a plan, a budget row as `MassBudget`, the trackers set from the core's state; from step 4a a `MomentumPredictor2` from `MomentumPredictor`'s arguments; from step 4b a `PressureCorrector2` from `PressureCorrector`'s, the multigrid's keys from the reference's constants, a correction as `PressureCorrection` and a breakdown as the reference's error; from step 5a a `KEpsilon2` from `KEpsilonModel`'s arguments and a `TurbulenceBoundary2` from `TurbulenceBoundary`'s, the faces that admit air read from the shared coverage in its order, their results as `TurbulenceState` and `TurbulenceConditions` and a positivity failure as `PositivityError`; from step 5b a `StoppingRule2` from `ErrorEstimateRule`'s arguments, a steady solve's modules on one grid (`flow_modules`), a `Flow2` from a `StaggeredSolver`'s numbers (`flow_solver`) and a chunk's failure as the reference's exception (`flow_error`)); tests/decimal_inverse.py (step 4b's round 1: the referee of the pseudo-inverses); src/core_backend.py (step 3b: `CoreMarch`, the march stepped through the core, which `time_integration.CoreRun` composes with `_Run` and `time_integration.run` builds under `solver.backend: core` since prompt 96 (prompt 91's `run`, which patched `_Run` for the call, is gone); from step 5b `CoreSolver`, `StaggeredSolver` with `solve_steady`'s outer iterations in a `Flow2`, chunked to the reference's checkpoints and to one iteration while `on_iteration` is given, its set-up, refusals, checkpoints and log lines the reference's own code, and `steady_solves_in_the_core`, which has `time_integration` build it); src/core_backend.py (planned, step 6); each module's reference as ADR-017 C maps it (momentum, pressure, multigrid, turbulence, stopping, solver_staggered, scalar_scheme, solver_transport, monitor, time_integration) | The nanobind module's arrays (dtype, shape, C order) match what core_backend hands in; double precision on the CPU; the reference's order where ADR-017 G copies it; REQ-N03's two levels. The names of a budget's ten terms and of the breach's four attributes, which core_backend maps to `MassBudget` and `ConservationBreachError`. The fields `set_interval` reads by name from a class's `ConcentrationFaces` and its `Recirculation`, and `u` and `v` from a drift's `FaceVelocities`: a renamed field fails at the call, not at the build. The march's: the recovery state's six names and shapes, `RecoveryTracker.state`'s, and the arrival maps' shape, `ArrivalTracker.state`'s, which `src/core_backend.py` hands between the two; `time_integration.CoreRun` is `core_backend.CoreMarch` mixed into `_Run`, whose `march` it replaces, so a change of `_Run.march`'s signature or of the calls `run` makes around it is one `CoreMarch` must follow. From round 1 of step 3b `March2.restore`, `interval` and `march` read the step count, the times and the plan's counts as `dt` is read: a bool, a float where a count is read, a time that is not finite and a negative step count are refused (a NaN arrival time, the maps' state before their first update, is not); `March2` and `TransportSolver2` read their solver's arguments in one place; a march stopped by a breach or a refused step leaves the run finished, the step half taken, so only `restore` makes it one at a step boundary again (`core/include/cfdcore/march.hpp`); and `src/core_backend.py` reads the stop reason the core returns and refuses one its state does not bear out. The momentum predictor's: the three entries of an edge's tangential condition (`is_dirichlet`, `value`, `wall_distance`) and the four edges' order (bottom, top, left, right), `wall_mu`'s corner layout, and `a_p_u` and `a_p_v` positive exactly at the faces the pressure correction may correct; a change of `MomentumPredictor`'s arithmetic, of `StaggeredBoundary.tangential_conditions` or of `vent_faces` is one `core/` must follow. The pressure correction's: the edges' order of the outlets (left, right, bottom, top), the order of the five coefficient arrays, the five keys' order, and `PressureBreakdown`'s two attributes; a change of the arithmetic of `PressureCorrector`, `conjugate_gradient` or `Multigrid`, or of `StaggeredBoundary.pressure_outlets`, is one `core/` must follow. The turbulence model's: the attributes read by name from a state, faces and conditions; the edges' order (bottom, top, left, right) of the walls and the tangential conditions and the order of the faces that admit air, which is the order `initial_values` sums in; the seven constants' order of a variant; `PositivityFailure`'s six attributes; and NumPy's float64 log and power loops, the C library's only where its AVX-512 ones are off or absent (CI's core job sets `NPY_DISABLE_CPU_FEATURES=X86_V4`); a change of the arithmetic of `KEpsilonModel`, `TurbulenceBoundary` or their free functions, of `StaggeredBoundary.wall_faces` or of the vents' runs is one `core/` must follow. The outer iteration's: `tests/core_driver.CoreSolver` subclasses `StaggeredSolver` and copies `solve_steady`'s lines around the loop (the refusals, `_warm`, `_resumed`, `_new_rule`, `_checkpoint`, `_finite` are called as they are), so a change of `solve_steady` or of those methods is one the driver must follow until step 6; the rule's tuple's order (`window`, `velocity_scale`, `flux_scale`, `iteration_error_tol`, `mass_imbalance_tol`), a chunk's record names, a failure's type names and messages, and `RATE_WINDOW`, which the core does not hold; a change of the arithmetic of `ErrorEstimateRule`, `viscosity_scale`, `_imbalance_summary`, `_extrapolate_outlets`, `_effective_viscosity` or `_turbulence_step` is one `core/` must follow. From step 7's sixth pass, prompt 103: the pressure correction on the device (`core/cuda/include/cfdcore/cuda/pressure.hpp`: `cuda::pressure::solver` on a layout and `corrector` on a grid, its `shape` (`block_cells`; `coarsest_on_host` and the free `pseudo_inverse` until prompt 108 removed them)), each element the CPU core's expression transcribed and every value its bits; `pressure::correction<D>`, the interface a correction made elsewhere implements, `solve_status::device_error`, which the CPU core's own solve never returns, and `flow::modules::correction`, called in the corrector's place where given; the module's `DevicePressureCorrector2`, `DeviceMultigrid2`, `device_apply_operator`, `device_pressure_cg`, `device_pressure_precondition`, `device_pseudo_inverse` (removed by prompt 108), and `Flow2`'s `device`, whose CUDA error raises `_cfdcore.DeviceError` (ADR-018 A, F, G and J as built). From step 7's seventh pass, prompt 104: the C library's `log`, `exp` and `pow` on the device (`core/cuda/include/cfdcore/cuda/elementary.hpp`, `cuda::elementary::evaluate`; the device functions in `core/cuda/src/elementary.cuh`, a transcription of Arm's optimized-routines `v26.07` whose files and licence are in `core/cuda/third_party/optimized-routines/`, its tables generated from Arm's data files), every value this machine's C library's, whose glibc 2.39 FMA variants it matches fused operation for fused operation; and the momentum predictor on the device (`core/cuda/include/cfdcore/cuda/momentum.hpp`: `cuda::momentum::predictor`, built from the CPU core's `predictor_input<2>`, its `predict`, `equations` and `stencil_viscosity` the CPU core's bit for bit, and the resident call's `upload`, `launch`, `synchronize` and `download`), each element the CPU core's expression transcribed; the module's `DeviceMomentumPredictor2`, and `MomentumPredictor2.coefficients`'s `"source"` (ADR-018 D and G as built). The `cuda` backend's stage list is unchanged. From step 7's seventh pass, second half, prompt 105: the rest of the flow solve on the device, the CPU core's bit for bit: the turbulence model and its boundary (`core/cuda/include/cfdcore/cuda/turbulence.hpp`: `cuda::turbulence::model` and `cuda::walls::boundary`, each made from the CPU core's `model<2>` and `boundary<2>`, whose accessors it reads), and the outer iteration resident (`core/cuda/include/cfdcore/cuda/flow.hpp`: `cuda::flow::solver` on the device's predictor, corrector, model and walls and the CPU core's outlets, its `start`, `restore`, `run`, `fields` and `window` the CPU core's `flow::solver<2>`'s, a chunk of outer iterations one graph); `device_resources::share_stream`, `graph_builder::stream` and the hand-over's `flow_source` (`run.hpp`), which `cuda::march::run::interval` and the class step's `set_interval` copy on the device; the predictor's and the corrector's hooks the flow solve records into its graph; the CPU core's `model<2>`, `boundary<2>` and `outlets` gain read accessors and nothing else; the module's `DeviceKEpsilon2`, `DeviceTurbulenceBoundary2` and `DeviceFlow2` (`Flow2`'s interface), and `DeviceMarch2.interval`'s `flow` and `handovers` (ADR-018 A, C, F and J as built). The `cuda` backend's stage list is `("march", "flow")`. A change of the arithmetic of the CPU core's turbulence model, walls, stopping rule or outer iteration is one the device's transcription in `core/cuda/src/turbulence.cu` and `flow.cu` must follow. From Phase 6's gate, prompt 108: the device form of the coarsest pseudo-inverse removed (Alex, 2026-12-04; ADR-018 F): wherever there is a coarsest level (the multigrid) it is formed by the CPU core's eigensolver (`dense::semidefinite`) between two launches, in the planted `solver` (its build, its preconditioner and its solve, now two graphs) and in the `corrector`, the host step written once in `solver::state`; the corrector's form follows its preconditioner (`corrector::has_coarsest`, the binding's `DevicePressureCorrector2.has_coarsest`), `add_resident` takes part 0 without a coarsest level and parts 1 and 2 with one, `shape` is `block_cells` alone, and the flow solve's outer iteration under the multigrid is two launches with the host step between (`record_split`). Under the Jacobi preconditioner a correction is one graph and the flow solve's chunk one graph, its conjugate gradients' while node nested in the outer iteration's. Gone: `eigen_kernel` and the one-block eigensolver, `cuda::pressure::pseudo_inverse` and `_cfdcore.device_pseudo_inverse`, `correction_times::pseudo_inverse`, `DevicePressureCorrector2`'s `coarsest_on_host` and `core_backend.COARSEST_ON_HOST`. Every result's bits are unchanged. |
| time_integration.py | nothing in src/ imports it (ADR-014 G; the cycle with core_backend of prompt 96 is gone, prompt 96b); scripts/run_scenario.py (built at step 4, the runner step 7's runs go through; RunRecord's latencies, map_latencies and arrival since ADR-015 step 3), tests/test_time_integration.py; tests/test_core_march.py (`CoreRun`, `_Run`, `IntervalPlan`, `MarchStep`, `RecoveryTracker`, `Provenance`). It imports src/core_backend.py (`CoreMarch`, the core's march, which `CoreRun` composes with `_Run`, and `steady_solver`, the one factory of a steady solver on either backend) and src/march_records.py (`IntervalPlan`, `MarchStep`, the 100:1 constants and `copies_of`, which it still names); src/core_backend.py imports neither time_integration nor `_Run`, so the map reads no cycle (prompt 96b) | Timestep sequence and output trigger logic unchanged: one step for every class, the interval to the next switch divided into equal steps with the last on the switch exactly, the concentration fields and the budget carried across a switch unchanged (ADR-014 A); frames at step 0, every output_interval and the last step, sensor readings every step flushed before each checkpoint, the march checkpoint after its step's frame, so a restart is the uninterrupted run bitwise; the recovery outputs (ADR-014 C) as RecoveryRecord defines them. run_scenario.py reads RunRecord's fields and RecoveryRecord's by name, so a field renamed in either is renamed in its summary. Since step 6b: run dispatches on config.transient to tier 2 (solve_transient, forces.ForceGauge, forces.strouhal, RunFile's /transient/ groups and the transient checkpoint) and returns TransientRunRecord; scripts/run_scenario.py summarises it and scripts/benchmark.py's VAL-022 rows run through it. Since ADR-015 step 4: FLOW_FREE_SECTIONS includes `placement`, which no solve reads. Since Phase 6 step 3b the compiled core's march (`march`, `recovery`, `arrival`, `channels`) reproduces `_Run.march`'s inner loop, `IntervalPlan.time` and `RecoveryTracker` bit for bit, and tests/test_core_march.py compares them step by step: a change to `_Run.march`'s order of operations, to `IntervalPlan.time`, or to `RecoveryTracker.update`, `held`, `state` or `restore` is a change to the core's, and the parity tests fail until it is made there. `CoreRun` is `core_backend.CoreMarch` mixed into `_Run`, which `CoreMarch` reads through the members it declares (`config`, `run`, `on_step`, `mesh`, `manager`, `intervals`, `n_classes`, `live`, `cells`, `events`, `states`, `arrival`, `tracker`, `monitor`) and the methods `faces`, `observe`, `noted`, `carried`, `arrival_record` and `flush`: a change of one of them is one `CoreMarch` must follow. Since prompt 107 `CoreMarch` has its own `flush` (the rows as slabs) and reads `names`, `records_sweeps` and `write_alert_table` (the alert table `_Run.flush` writes); `_Run.flush` and the reference's march are unchanged, so a change to what `_Run.flush` writes is one `CoreMarch.flush` must follow, and tests/test_host_work.py compares the two byte for byte. |
| core_backend.py (Phase 6 step 6a, prompt 96, ADR-017 B and E; tests/core_driver.py and tests/core_mapping.py moved into it) | time_integration (`_run_state` builds `CoreRun` and `_Run._solve` builds its solver through `steady_solver`, each importing this module inside the call, so section 3.1's cycle core_backend -> time_integration -> core_backend is one of a call, not of a module's load); scripts/benchmark.py (`steady_solver`); scripts/run_scenario.py (prompt 107: `DEVICE_LOST_ERROR`, `PLACE_ATTR`, `device_error_number` and `inject_device_fault`, for the resume after the device's error 719; prompt 108: the runner's child runs in a session of its own, an interrupt is passed to it with `GRACE_SECONDS`, 30, before a kill, and on Linux the child ends with its runner, `prctl(PR_SET_PDEATHSIG)`); the parity modules tests/test_core_*.py and the probes of prompts 90 to 96 | `CoreRun` subclasses `_Run` and replaces `march` alone, its monitor on the readings and channels the core's march returns (`AlertMonitor.update_from_readings`) unless `monitor_reads_fields`; `CoreSolver` subclasses `StaggeredSolver`, replaces `solve_steady` and refuses `solve_transient` (ADR-017 F); `steady_solver(mesh, config, boundary, *, reference)` builds a `CoreSolver` under `core` and `cuda` and the class `reference` names otherwise, so a caller's name for `StaggeredSolver` (a test's substitute) is what the reference builds. `_cfdcore` is imported inside the functions that call it, so the module loads where the core is not built, and `require_core(config)` (first in `CoreSolver` and `CoreRun`) refuses a build where it cannot be imported, and under `cuda` where it was built without `CFD_CORE_CUDA` or finds no device (prompt 99); `DEVICE_STAGES` (`("march",)` since prompt 102, `("march", "pressure")` since prompt 103, `("march", "flow")` since prompt 105) and `device_stages(config)` give the stages a cuda run records, and `core_march` builds `_cfdcore.DeviceMarch2` under cuda and `_cfdcore.March2` otherwise; under cuda `flow_modules` builds the device's predictor, corrector, turbulence model and walls (`device_momentum_predictor`, `device_pressure_corrector`, `DeviceFlowModules`, `FlowModules.device`) and `flow_solver` returns a `_cfdcore.DeviceFlow2` on them, `Flow2`'s interface, the whole flow solve the device's; `COARSEST_ON_HOST` picks the corrector's form of the coarsest pseudo-inverse (the same bits either way); `CoreSolver.device_flow` keeps a solve's device flow solve, which `time_integration` hands `CoreMarch.set_interval` as `flow`, so the march copies the flow state on the device; `CoreMarch` hands `flush` each step's sweep counts and cap flags as `march(n)` returns them (`sweeps`, `converged`, ADR-018 I); since prompt 107 a march call's rows are taken on their arrays (`AlertMonitor.update_from_chunk`, the rows held as slabs and written by `CoreMarch.flush`, which writes what `_Run.flush` writes from the same rows one by one), and under cuda the call's writes run on a thread of their own (`_Writer`) while the device runs the next call, the binding's `DeviceMarch2.march` releasing the GIL as it waits; the device's reads a frame or checkpoint needs (the class fields, the trackers' states) are made before the next call; a `_cfdcore.DeviceError` out of the march or a flow solve carries `place` (`mark_place`), and `inject_device_fault` is the scenario runner's test-only fault; the binding imports nothing from `src`. The module imports nothing of `time_integration` (prompt 96b): `CoreMarch` is the core's march as a mixin that `time_integration.CoreRun` composes with `_Run`, and `src/march_records.py` holds what both runs share. A change to `_Run.march`'s signature, to `solve_steady`'s set-up, checkpoints or log lines, or to a binding call is one this module follows, and tests/test_core_backend.py runs a scenario on both backends through it. |
| device_lock.py (prompt 107; `inherited_fd` since prompt 107b) | scripts/run_scenario.py (`supervise` takes the lock before its child starts and hands the child its open file; the child's `hold_for_device` finds it through `inherited_fd`); scripts/benchmark.py (`hold_for_device` under `--backend cuda`); tests/test_device_safeguards.py and tests/test_run_scenario_resume.py | `DeviceLock(path=None, say=None)` takes an exclusive lock on the file `lock_path()` names (`CFD_DEVICE_LOCK`, else `~/.cfd_clean_room/device.lock`) with `acquire() -> float` (the seconds waited, saying so once when the lock is held, polling every `POLL_SECONDS`), `release()`, `held` and `fileno()` (RuntimeError when not held); the lock is the operating system's lock on the open file (`fcntl.flock`, `msvcrt.locking` on Windows), so it ends with the last process holding the file open. `hold_for_device(say=None) -> DeviceLock | None` is what a run calls before it opens the device: None where the parent handed its lock down. `inherited_fd() -> int | None` reads `CFD_DEVICE_LOCK_FD` and refuses (ValueError) what is not an open descriptor, not the lock's file by device and inode, or that file where another process holds the lock; `held_here() -> bool`. The suites take no lock (CLAUDE.md's rule covers them). A change to the lock's file, its variables or `inherited_fd`'s rules is one scripts/run_scenario.py's child and the harness follow. |
| placement.py | docs/reports/probe76/tables76.py (ADR-015 step 5); scripts/visual_frames.py (Phase 7, prompt 109: latency); tests/test_placement.py, tests/test_time_integration.py, tests/test_sensor_evaluation.py | The unit is (scenario, event, channel), channel k the sum of class k and every larger class (class k alone for an older file's maps, flagged by the counting), so a scenario's second event is scored as its own; a Score's mean caps an undetected unit at its own run's t_final minus its onset, which RunArrival carries; `search` reports the units no candidate reaches and scores over the rest, so a layout given beside it is scored over `exclude_units` of the same units, and `rank` refuses two unit sets or layouts of two countings; no score or search compares the two countings (`detection_units` refuses maps of both, `search_roles` refuses detection and all-clear units of different ones), and every record that carries a counting (`RunArrival`, `Units`, `ClearUnits`, `Layout`) takes it without a default; the candidates read every configuration's segments and each scenario interval's through boundary_registry and staggered's obstacle faces, and every scenario's source boxes from config's Source events, so a change to which faces a segment covers, or to the Source dataclass, is a change to which cells are candidates. Since prompt 76b the caller passes every scored scenario's configuration (one configuration still works, and gives that scenario's exclusions only); the all-clear units read the stored frames and EventSpec.end, so a change to the frames' cadence changes the clear times' resolution. |
| io_manager.py | time_integration (built at ADR-014 step 4); monitor (ArrivalRecord and the three input checks, since ADR-015 step 3); placement (RunFile, TransportFrames and the checks); scripts/run_scenario.py (RecoveryRecord); scripts/visual_frames.py (Phase 7, prompt 109: RunFile's read_config, read_frames, read_arrival, flow_fingerprints and read_flow_state, CUMULATIVE); tests/test_io_manager.py | The run file's groups and dataset names (ADR-014 D) unchanged, so a run file written before a change still restarts after it (three breaks: ADR-015 step 2, a restart of a run with sensors needs the alert monitor's arrays in the march checkpoint; step 3, every restart needs the arrival tracker's; a checkpoint written before either step is refused with a KeyError saying so; prompt 81, a checkpoint whose maps carry no `COUNTING_STATE` was made by the per-class code and is refused with a ValueError, by `run` and by `ArrivalTracker.restore`; the counting of `/arrival/`, `/recovery/` and `/transport/alerts/` is a required field of the record that writes it, and a group written before prompt 81 reads as `PER_CLASS`); /transport/ keeps FieldHistory's keys (steps, times, C_<k>), so Phase 7 reads one format; the checkpoint file's /steady_checkpoint/ holds every field of SteadyCheckpoint and /checkpoint/ the march's step, time, class fields and budgets, all as "<f8", so a restart from them is the uninterrupted run bitwise; the checkpoint file is replaced whole by os.replace and never written in place; RESTART_EXCLUDED_KEYS is the one list of keys a restart may change, and a key added to it widens what a restart accepts. It reads MassBudget's fields by name (BUDGET_TERMS) and SteadyCheckpoint's, so a field added to either is added here; since ADR-016 a file's budget rows are read by the terms the file names, so a file written before the leftover column reads with the leftover None, and its checkpoint does not restart (time_integration refuses it). Since step 6b: /transient/ (frames, the per-step StepSeries) and /transient_checkpoint/ (TransientResume's two levels); discard_after trims the tier-2 frames and rows too, so a tier-2 restart writes them again once. Since the step 3 fix pass (prompt 74b): `real_number`, `checked_thresholds` and `checked_onsets` are public and are the one check of the class thresholds, the onsets and the real numbers that reach the arrival maps (the tracker, ArrivalRecord, AlertMonitor.latencies and placement's frames reader); a change to what they refuse is a change to all four, and `latencies` now refuses a negative onset as the tracker does. Since prompt 75b: RESTART_EXCLUDED_SECTIONS (the placement section) joins RESTART_EXCLUDED_KEYS in the restart hash, so the set of keys a restart may change is the keys and the sections, and the refusal's message names both. Since prompt 107: /config's `device_resumes` (DEVICE_RESUMES_ATTR, JSON text), a cuda run's resumes after the device's error 719, which the scenario runner writes and nothing of the run reads, absent from a run not resumed; scripts/compare_runs.py's byte-for-byte comparison allows it beside the stage list (`RUN_RECORD_ATTRS`). |
| forces.py | time_integration (tier 2, step 6b); tests/test_forces.py | ForceGauge reads the pressure of the live cell beside each face and the shear by the momentum predictor's obstacle wall stencil: a change to either stencil in momentum.py changes what the gauge must read to stay consistent with the discrete equations. ObstacleForces' signs (+x downstream, +y up) and the coefficients' 0.5 rho U^2 D, D the obstacle's height, are what the VAL-022 rows score; strouhal's ten periods and its refusal are VAL-022's instrument. |

### 3.3 Cross-Cutting Concerns

These concerns span multiple modules. Changes to any of them require checking all modules that participate.

**Array conventions:** All 2D field arrays are shape `[ny, nx]`, row-major, contiguous, dtype `float64`. Every module that creates, passes, or receives a field array must follow this convention. A change to array layout or dtype cascades to every module.

**Unit system:** SI throughout. Meters, seconds, kilograms, Pascals. No CGS, no imperial, no implicit unit conversions. All values in config are SI.

**Coordinate system:** Origin at bottom-left of the domain. x increases left-to-right, y increases bottom-to-top. Gravity acts in the -y direction. Consistent across mesh, boundary, solver, and visualization.

### 3.4 Components

Generated. The responsibility and serves columns are editorial and come from `docs/system_map_annotations.toml`; the generator refuses to run when a module has no entry.

<!-- BEGIN GENERATED: components -->
| Module | Lines | Responsibility | Declares it serves |
|---|---|---|---|
| `src/boundary_concentration.py` | 433 | Derives the per-face concentration conditions of each particle class from the registry's shared coverage and ParticlePhysics: the concentration an inlet carries, the deposition velocity and surface code at every wall and obstacle face, and the mask of faces that carry the settling increment, as read-only face-shaped data for the transport solver. | S12.1, T09, T10 |
| `src/boundary_registry.py` | 469 | Interprets the configured boundary segments once, answering which segment covers each point along a domain edge and which condition and prescribed velocity hold there, SOLID cells read as walls, for both boundary imposition layers: the staggered velocity layer and the concentration layer. | S12.1 |
| `src/boundary_staggered.py` | 693 | Writes Dirichlet normal velocities exactly into the staggered domain-face entries and exposes the tangential wall values, wall distances, pressure outlets and wall faces as data for the momentum and pressure steps and the wall functions. | S12 |
| `src/boundary_vents.py` | 250 | Derives the mesh faces each equipment vent covers on its obstacle face, from the staggered layout's obstacle-face inputs and the registry's first-match coverage, with the face masks the velocity, turbulence and concentration layers read, and refuses a vent that covers no face or a recirculating pair whose flows differ on the faces. | S12.1 |
| `src/config.py` | 3303 | Loads the YAML configuration into typed dataclasses and rejects missing keys, wrong types and out-of-range values at load time. | A02, A03, C01, C02, C03, S10 |
| `src/constants.py` | 8 | Holds the physical constants shared by every module so that none of them defines its own copy. | C04 |
| `src/core_backend.py` | 2610 | Runs a scenario and its steady solves on the compiled core under solver.backend core, and under cuda with the whole run on the device (the march, prompt 102, and the flow solve, prompt 105, whose resident flow state the device's march copies on the device) recorded in the run file and refused where the module was built without CUDA or finds no device: builds each of the core's modules from the reference's own arguments, hands the core plain data and maps what it returns to the reference's types and exceptions, gives the reference's run its march in the core (the CoreMarch mixin that time_integration composes into its CoreRun: batches between output steps, each batch's rows taken on their arrays and, under cuda, written on a thread of their own while the device runs the next batch, the alert monitor on the readings the core returns; a device error marked with where the run stood, and the scenario runner's test-only fault), solves each steady flow state's outer iterations in the core with the reference's set-up, checkpoints and log lines, and gives time_integration and the benchmark harness the one factory of a steady solver on either backend; it imports nothing of the run's module and computes nothing itself. | N03, S06 |
| `src/decision_reference.py` | 712 | Answers the decision tools' four questions from the release record alone (REQ-D02 to REQ-D06, which the system model alone holds), as pure functions importing nothing of the solvers: detection at a noise floor over a release size, coverage with region weights and a time budget, greedy placement with ties to the lowest index, backtracking with the release's time and size unknown, and the whole room's clean time, interpolating between ladder levels in the logarithm of the level. | none |
| `src/device_lock.py` | 245 | Holds the shared device's lock: an exclusive lock on a file under the user's home that a cuda run takes before it opens the device and the operating system releases when the holder ends, which the scenario runner (holding it across its child's resumes after the device's error 719) and the validation harness take, a second run waiting and saying so; no server, no socket (prompt 107). | S06 |
| `src/forces.py` | 350 | Integrates the pressure and shear the staggered fields put on a named obstacle's faces, read where the momentum predictor's stencils put them, into its drag and lift and their coefficients, and reads the Strouhal number of a lift signal from its last ten periods' interpolated zero crossings with the spectrum's peak as the cross-check, refusing fewer than ten. | none |
| `src/io_manager.py` | 2496 | Writes a run's HDF5 run file by appending (the merged configuration with its restart hash, the flow states, the transport frames, budgets, sensor readings, the implicit solve's sweep counts per step and class and the alert table, a clean-out's recovery outputs and the arrival maps) and its checkpoint file by atomic replacement (the march's checkpoint and the steady solve's), reads each back bitwise, and refuses a restart under a changed configuration, so a killed or capped run continues to what the uninterrupted run reaches. | none |
| `src/march_records.py` | 136 | Holds the records and constants the reference's march and the core's share, an interval as the march steps it, what on_step is handed, the recovery challenge's 100:1 constants, the copy of a budget list and the two methods the core asks of a recovery tracker, so that time_integration and core_backend need not import each other; it computes nothing. | N03, S06 |
| `src/mesh.py` | 465 | Builds the structured grid, uniform, geometrically clustered at the walls or between interior breakpoints the loader derives, with the face, center, width and center-to-center arrays a face-based stencil needs, and classifies each cell as FLUID, SOLID or BOUNDARY. | S11 |
| `src/momentum.py` | 1191 | Predicts u* and v* on the staggered grid with QUICK advection by deferred correction over an upwind implicit matrix, a configured number of under-relaxed Jacobi sweeps per call, an optional per-cell viscosity field with its face rule and stress source, the domain edge's wall stencil at obstacle faces, and an optional implicit Euler or BDF2 time derivative at the unknown faces, and returns the diagonal coefficients the pressure correction needs. | S07, S09, S14 |
| `src/monitor.py` | 1267 | Reads each sensor's cell of every class field after every step by ADR-014 C's cell rule and sums the counter's channels (each class and every larger one, ISO 14644-1's cumulative counts), opens an alert at the first channel reading at or above its threshold and closes it at the first below, keeping each alert's times, opening reading and peak, gives each sensor's latency from each event onset, keeps the arrival maps (per contaminating event of the plan, channel and non-SOLID cell, the first step time at or after the onset at or above the threshold) by the same rule, and carries both states for the checkpoint; it reads the fields and never writes them. | A01, A02, A04, A06 |
| `src/multigrid.py` | 384 | Builds an additive-correction multigrid hierarchy from a five-point pressure system by 2x2 aggregation, its coarse operators the exact Galerkin sums with no probing, and applies one symmetric V-cycle with weighted Jacobi smoothing and a dense pseudo-inverse on the coarsest level as the preconditioner of the pressure correction's conjugate gradients. | S08 |
| `src/particles.py` | 267 | Computes per-size-class transport properties: Cunningham correction, settling velocity, Brownian diffusion, deposition velocity and HEPA efficiency. | T03, T04, T09, T10 |
| `src/placement.py` | 2117 | Reads a run file's arrival maps for sensor placement (its /arrival/ maps, resolved to the step, or for a file written before them the maps rebuilt from its stored frames at the output cadence by the same rule, flagged as frame-resolved with the reason), stacks runs' latencies into (scenario, event, class) units, scores any layout by lookup under the worst-case, mean and coverage rules, states the candidate cells by mounting surface and standoff or a floor stand's height band, excluding the cells near any scored scenario's openings and source boxes, searches the best layout of a count (exact for one and two sensors and for the worst case at any count by a set cover), ranks layouts, and for the all-clear role reads each cell's clear time after a scenario's last event from the stored frames, a layout's and the room's clear times and the premature interval between them, and adds all-clear sensors to a detection layout one at a time, and marks a latency that falls after an event's end has changed the scenario's flow state. | A04, A05 |
| `src/pressure.py` | 859 | Assembles the staggered pressure correction equation from the momentum diagonals with the discrete divergence of u* as its right-hand side, solves it by conjugate gradients preconditioned with its diagonal or, under the pressure_preconditioner key, with one multigrid V-cycle per iteration, to a relative residual, a rounding floor or a reported iteration cap, corrects the face velocities and updates the pressure. | S04, S08 |
| `src/release_batch.py` | 1250 | Runs the release batch of the decision tools (REQ-D01, which the system model alone holds): the equipment dust scenario's source moved to each spot of a lattice over the air, on a stored normal operation flow state, through scripts/run_scenario.py in segments until the room holds clean or a cap, and reads each run's frames into a record per unit release of the first time each candidate point reaches each level of a ladder and the last time the room was at or above it; one record per spot written whole, so a killed batch resumes, and the batch file assembled from them. | none |
| `src/scalar_scheme.py` | 690 | Holds the cell-centred scalar scheme the transport solver and the k-epsilon model share: QUICK's face value bounded by the UMIST limiter, the advective flux along one axis with the inflow value or the upwind cell at a domain face, and the backward Euler solve of diffusion with a non-negative cell sink by Jacobi or, for k and eps, by diagonal-preconditioned conjugate gradients that fall back to Jacobi on the cap or a non-positive value, on per-face conductances with one step or a step per cell, with an optional mask of cells held at their value. | S15, T12 |
| `src/scenarios.py` | 404 | Turns a loaded scenario into its intervals between event boundaries, keys each interval's flow state by a fingerprint of the segment keys the velocity layer reads so transport-only events add no state, and gives the source rate of every class at a time, an interval's concentration boundary and the initial fields on the mesh; it solves and marches nothing. | none |
| `src/solver_staggered.py` | 1398 | Runs steady SIMPLE on the staggered grid as one outer loop over the momentum predictor and the pressure correction, with the turbulence section one k and eps step and the relaxed eddy viscosity inside it, returning cell-centered fields through the harness's callback shape and exposing the final faces as FaceVelocities; stops by the velocity-step rule or, when configured, by the error-estimate rule; and marches a laminar flow state through implicit time steps, BDF2 after an implicit Euler first step, each to a velocity-step criterion with a cap that fails the run. | S01, S02, S03, S04, S05, S07, S13, S14, S15 |
| `src/solver_transport.py` | 1232 | Advances one particle class one explicit step on the staggered face velocities: QUICK's face value bounded by the UMIST limiter under forward Euler at a Courant number the configuration sets, implicit diffusion and deposition by Jacobi on per-face conductances, the Brownian coefficient plus nu_t / Sc_t on interior faces when handed an eddy viscosity field, the settling increment on interior faces, sources added and booked, SOLID cells zero; keeps one MassBudget per class and defines FieldHistory, the output contract for the animation. | N01, T01, T03, T04, T05, T06, T07, T08, T11, T12, T13 |
| `src/staggered.py` | 443 | Defines the staggered (MAC) field layout: shapes and allocation of face-centered u and v and cell-centered p, the face-to-center averaging the solver applies before returning, and FaceVelocities, the read-only face pair the solver exposes and the transport solver advects with. | S07, S13 |
| `src/stopping.py` | 408 | Decides when the steady outer iteration has converged, on four conditions: (a) the iteration error estimated from the step and its fitted geometric rate, over a physical velocity scale; (b) the worst per-cell mass imbalance against its own tolerance; (c) the summed imbalance over the through-flow, which shares the tolerance of (a); and (d) the signed imbalance summed over the domain, which shares the tolerance of (b); and with the turbulence model a fifth, (e), the same estimate on the eddy viscosity over the molecular viscosity plus the median eddy viscosity of the FLUID cells, which the solver passes each outer iteration. Also defines IterationState, the snapshot a solver hands its callback once per outer iteration. | S01, S04 |
| `src/time_integration.py` | 1784 | Runs a scenario under tier 1: solves each distinct flow state once, warm-started from the state before it, or reuses one a run file holds, then marches every particle class at one step through the intervals, dividing each into equal steps under the stable step and carrying the fields and budgets across each switch, writing frames, budgets, sensor readings, each step's sweep counts, the alert monitor's table and checkpoints through the run file, continuing a run from its checkpoint, keeping the arrival maps of every run every step and for a clean-out the recovery outputs, and giving each sensor's latency per contaminating event from the monitor and from the maps; under solver.backend core or cuda composes core_backend's march into its own run (CoreRun) and builds each steady solver through core_backend's factory; under tier 2 marches the flow itself through solve_transient, writing its frames, per-step counts, lift and drag and two-level checkpoints, restarting bitwise, and reading the Strouhal number and drag coefficient at the end; it discretises nothing. | A04, N01 |
| `src/turbulence.py` | 1622 | Advances the k-epsilon model's k and eps one step on a prescribed face velocity field, standard or RNG with each variant's constants as module data: advection, explicit growth from the strain the faces give and implicit decay and diffusion through the shared scalar scheme, boundary values from a conditions object the caller builds each step, the kinematic eddy viscosity, and an assertion that k and eps are positive and finite after every step; and the scalable wall functions, which build those conditions, the wall viscosity of the momentum wall faces and the inlet values the coupled solve starts from. | S14, S15, S17 |

Total 29 Python files, 27486 lines. 1 empty `__init__.py` carry no row: a package marker with no code has no responsibility to record.

`Declares it serves` is an EDITORIAL CLAIM read from `docs/system_map_annotations.toml`. It says which requirements a module is meant to satisfy, not that it does. Whether a requirement is met is answered by the tests named in the register's `Verified By` column.
<!-- END GENERATED: components -->

### 3.5 Runtime Edges

Generated. Static import analysis cannot see a function bound into a registry by a decorator, so this table lists every non-inert decorator application in `src/`.

<!-- BEGIN GENERATED: runtime-edges -->
| Registry | Bound in | Applications | Functions |
|---|---|---|---|

**No runtime-bound edges.** Every decorator in `src/` is one of the inert set (`dataclass`, `staticmethod`, `property` and their kin), which bind nothing into a dispatch registry. The dependency matrix above is therefore the complete dispatch story for this system: nothing is bound at runtime that the import graph cannot see. This table exists so that the day a registry appears, it shows up here as a row rather than as silence.

**Source-derived. Nothing here is evidence about a running process.** These are decorator applications counted in the source text. `Applications` exceeds `Functions` where one function carries several non-inert decorators.
<!-- END GENERATED: runtime-edges -->

### 3.6 Source Fingerprint

<!-- BEGIN GENERATED: source-fingerprint -->
| Property | Value |
|---|---|
| Scope | `src/**/*.py` |
| Files hashed | 29 |
| Digest | `sha256:5e74734e7dd52b2f8fd8a96f2e9472aade5429644946f7c1d58f80c86a7ed754` |

This is what lets the document answer whether it is current, which is the one question a stale table cannot be asked. `python scripts/gen_system_map.py --check` recomputes the whole set of generated regions, this digest included, and exits non-zero on any disagreement.

A disagreement means the source tree moved and this document did not. It does not mean any hand-authored section is wrong, and in particular it says nothing about section 2, which no generator touches.
<!-- END GENERATED: source-fingerprint -->

---

## 4. Interface Contracts (Summary)

Detailed interface contracts are in the development plan. This section provides a quick reference for the reviewer.

### config.py --> all modules

```
SimConfig:
    SimConfig(yaml_path)            # load and validate a file
    SimConfig.from_dict(raw: dict, base_dir=None)   # same validation on a parsed mapping;
                                    # base_dir resolves a scenario's relative base (ADR-014 step 1)
    merged_mapping() -> dict        # a copy of the mapping it loaded: the file as read, or a
                                    # scenario's merged base with its scenario section after it;
                                    # what a run's /config records (prompt 64, ADR-014 step 4)
    room_width, room_height: float (meters)
    nx, ny: int
    transient: TransientSpec | None   # step 6b: scheme ("bdf2" default or
        # "implicit_euler", TRANSIENT_SCHEMES), step_tol > 0, step_cap > 0 int,
        # forces: ForceSpec(obstacle, reference_velocity) | None, the obstacle one
        # of obstacles; refused with a scenario section, with the turbulence
        # section, and unless solver.t_end is a whole number of steps of
        # solver.dt to a relative STEP_COUNT_ROUNDING (1e-9); unknown keys refused
    stretch_x, stretch_y: StretchSpec (ratio >= 1, or min_spacing, or breakpoints;
        one axis each)
        breakpoints: tuple[Breakpoint(at, spacing), ...] from 0 to the axis
        length, strictly increasing, each spacing positive and below the
        segments beside it; faces: breakpoint_faces(breakpoints), geometric
        from each segment's finer end, every breakpoint a face, no width
        above its segment's coarser spacing; refused at load unless the
        faces give domain.nx (ny) cells and no neighbour ratio exceeds
        MAX_GROWTH_RATIO (1.2) (ADR-014 decision 11, step 6b)
    rho, mu: float (SI)
    temperature: float (K)
    particle_sizes: list[float] (meters)
    particle_density: float (kg/m^3)
    mean_free_path: float (meters)
    boundary_layer_thickness: float (meters)
    hepa_reference: HepaReference (diameters + efficiencies)
    dt, t_end: float (seconds)
    output_interval: int
    convergence_tol: float
    max_simple_iter: int
    alpha_velocity: float (0, 1]
    alpha_pressure: float (0, 1]
    max_pressure_iter: int      # the CG iteration cap; required, no default; 5000 committed
    pressure_rtol: float        # relative residual of the pressure correction, in
                                # PRESSURE_RTOL_BOUNDS = [1e-10, 1); 1e-8 committed (ADR-013 D)
    momentum_sweeps: int        # optional, positive, default DEFAULT_MOMENTUM_SWEEPS = 1:
                                # momentum Jacobi sweeps per outer iteration (ECR-002 step 4)
    stopping_rule: str  # optional: "velocity_step" (default) or "error_estimate"
    iteration_error_tol: float  # optional, default 1e-6; error_estimate only
    mass_imbalance_tol: float  # optional, default 1e-10; error_estimate only
    pressure_preconditioner: str  # optional: "multigrid" (default, MULTIGRID, since
                                # prompt 54) or "jacobi" (PRESSURE_JACOBI);
                                # PRESSURE_PRECONDITIONERS lists both and
                                # DEFAULT_PRESSURE_PRECONDITIONER names the default;
                                # anything else raises
    checkpoint_interval: int | None  # optional, positive, None when absent (no
                                # periodic checkpoint): outer iterations between a
                                # steady solve's checkpoints and steps between a
                                # march's (ADR-014 D, step 3)
    # SOLVER_KEYS is the one ordered tuple of the fifteen keys above; the harness
    # records every row's params from it. solver.pressure_tol, the retired Jacobi
    # stop (RETIRED_PRESSURE_TOL_KEY), raises ValueError naming pressure_rtol;
    # any other key in the solver block raises ValueError at load
    transport: TransportSpec | None  # None when the section is absent (the validation cases)
        cfl_number: float (0, CFL_NUMBER_BOUND]  # the bound is 1/2, a module constant; 0.1 in use (ADR-011 I)
        advection_scheme: str       # "umist" (default) or "upwind"
        max_diffusion_iter: int     # positive
        diffusion_tol: float        # positive
        conservation_limit: float   # (0, 1); REQ-T05's limit on a class's budget, a
                                    # fraction of its particles supplied: 1e-4 (ADR-016)
        leftover_share: float       # (0, 1]; the fraction of it the implicit solve's
                                    # leftover is given, 0.1; both required, numbers
                                    # and not bools
        turbulent_schmidt: float | None  # optional, positive and finite, no default in code;
                                    # None when absent, and solve_timestep then refuses an
                                    # eddy_viscosity field (REQ-T13, ADR-012 decision 8)
    # any other key in the transport block raises ValueError at load
    turbulence: TurbulenceSpec | None  # None when the section is absent: the model is off (ADR-012 I)
        model: str                  # "k_epsilon"
        variant: str                # "standard" (default) or "rng" (ADR-012 A)
        wall_treatment: str         # "scalable_wall_functions" (ADR-012 B)
        cfl_number: float (0, CFL_NUMBER_BOUND]  # the k and eps pseudo-time Courant number (ADR-012 C)
        advection_scheme: str       # "upwind" (default) or "umist": the face value k and eps
                                    # are advected with (ADR-012 C and I, notes of 2026-10-10);
                                    # independent of the transport block's key and its default
        alpha_turbulence: float (0, 1]  # eddy-viscosity under-relaxation of the coupled solve
        max_iter: int               # positive; CG iteration cap of each k and eps solve
                                    # (Jacobi sweeps until prompt 51; the fallback's too)
        tol: float                  # positive; relative, as diffusion_tol
    # every key required but variant and advection_scheme; any other key raises ValueError at load, the model
    # constants included (they are src/turbulence.py's). With it present the flow solver runs
    # the coupled solve (ECR-002 step 6), stopping_rule must be error_estimate (refused at
    # load otherwise; the rule with condition (e), version 5 since 2026-10-11, scores the
    # turbulent cases), and every velocity_inlet
    # that admits air states turbulence_intensity and dissipation_length.
    boundaries: dict[str, BoundarySpec]
    obstacles: list[ObstacleSpec]
    scenario: ScenarioSpec | None   # ADR-014 B and G, built at step 1; None without the section
    # A file with a scenario section extends scenario.base (a path relative to the file):
    # the file's own sections merge over the base's (merge_mappings: mappings merge,
    # lists replace whole) and every attribute above is the merged base's. The file
    # states solver.t_end, solver.output_interval and transport.cfl_number itself.
    ScenarioSpec: base_path, base (the merged base, read-only), events: tuple[EventSpec, ...], t_end,
        hold_time (scenario.hold_time, seconds, or None; positive, below t_end, only with an
        initial event: a clean-out stops once the room has been within spec that long, step 4),
        path (the scenario file, None from from_dict), time_tolerance (EVENT_TIME_RTOL t_end)
        times() -> tuple[float, ...]          # 0, every event's start and end, t_end
        active(t) -> tuple[EventSpec, ...]    # start <= t < start + duration; never an initial
        is_active(event, t) -> bool           # the same, start and end read to time_tolerance
        mapping(events) -> dict               # the merged base with their replaces and sets applied
        # checkpoint_interval, listed here by ADR-014 G, is the solver block's (step 3)
    EventSpec: name, start, duration (None for an initial), change; end, segment
        Replace(segment, segments)            # segments: ((name, keys), ...), empty removes
        Set(segment, keys)
        Source(x_start, x_end, y_start, y_end, rate | emission)   # per class
        Initial(values, threshold_factor)     # values per class, resolved at load
    class_thresholds() -> tuple[float, ...]   # each class's threshold by diameter
    channel_classes() -> tuple[tuple[int, ...], ...]   # prompt 81 (ADR-015 C, amended
        # 2026-11-14): channel_classes(particle_sizes)
channel_classes(sizes) -> tuple[tuple[int, ...], ...]   # per class k, the classes whose
    # diameter is at or above class k's, largest first (ties: the higher index first),
    # the order every reader adds them in; the largest class's is that class alone.
    # scenario.hold_time's start check reads the initial levels' channel sums
    # refused at load (ValueError, TypeError for a wrong type): every rule of ADR-014 B
    # (tests/test_config.py, TestScenario*), and every interval's merged mapping must load
    # through from_dict; a recirculating pair of the base whose intake draws while no
    # discharge returns it is refused too. What needs the mesh (a source box with no
    # non-SOLID cell centre) is refused by ScenarioManager.
    # ADR-014 J, the equipment vents (step 0b, built 2026-10-16): BoundarySpec
    #   takes location "obstacle" with keys obstacle (an obstacle's name) and
    #   face (top, bottom, left, right); velocity_inlet and fixed_flow_outlet only
    sensors: list[SensorSpec]                 # ValueError for a name a sensor before it has
                                              # (the monitor keys alerts by name; prompt 73)
    thresholds: dict[str, float]
    # REQ-A03's two forms (ADR-015 C, step 2, prompt 73): the limits by size,
    # keyed by diameter text, or `thresholds: {iso_class: N}` alone, from
    # which the loader keys each class by repr(diameter) with
    # C_n = 10^N (0.1 um / D)^2.08 rounded to three significant figures (N = 5
    # gives the product file's five values bitwise). ValueError for N outside
    # ISO_CLASS_RANGE (1 to 9) or not finite, or iso_class beside another key
    # (a scenario's thresholds merge over its base's key by key); TypeError for
    # a non-number or a bool
    iso_class: float | None                   # N, or None for the size form
ISO_CLASS_KEY, ISO_CLASS_RANGE, ISO_REFERENCE_DIAMETER, ISO_EXPONENT,
    ISO_SIGNIFICANT_FIGURES                   # the formula's constants
    placement: PlacementSpec | None           # ADR-015 D, step 4 (prompt 75); None
    # without the section. PlacementSpec(mount, standoff, count, rule, within,
    # stand_height, all_clear): mount a non-empty list of MOUNT_SURFACES (walls,
    # ceiling, obstacle_tops, obstacle_sides, free, stand), none twice; standoff m
    # and count positive; rule one of PLACEMENT_RULES (WORST_CASE "worst_case",
    # MEAN "mean"); within s, optional, positive. stand_height (prompt 76b): two
    # numbers, low then high, m above the floor, required when mount names
    # MOUNT_STAND "stand" and checked whenever given (a run file's recorded
    # mapping merges over the base on disk, so a record from before the stand
    # reads the product's band); ValueError unless two values,
    # finite, low below high, low non-negative, high at most domain.height;
    # TypeError for a non-number or bool. all_clear (prompt 76b): an int from 0 to
    # count - 1, 0 when absent; TypeError for a non-int or bool. Unknown keys
    # refused; TypeError for a non-list mount, a non-str name, a non-number or
    # bool standoff or within, a non-int or bool count. The product file and its
    # three layout copies state walls, ceiling, obstacle tops and sides and a
    # stand, at 0.05 m and a stand height of 0.1 to 1.2 m, four sensors and no
    # all-clear sensor (all_clear 0, its position carried open), the worst case,
    # no within (Alex, 2026-11-07 and 2026-11-08)
```

```
BoundarySpec:
    type: str  # "wall", "velocity_inlet", "pressure_outlet", "fixed_flow_outlet"
    location: str  # "top", "bottom", "left", "right"; "obstacle" for a vent (ADR-014 J)
    x_start, x_end: float | None  # for top/bottom segments and vents on a top or bottom face
    y_start, y_end: float | None  # for left/right segments and vents on a side face
    velocity: float | None  # magnitude, decomposed normal to the boundary; on a fixed_flow_outlet, the outward normal velocity it holds, None to share the remaining inflow
    u_velocity: float | None  # explicit x-component at the face
    v_velocity: float | None  # explicit y-component at the face
    # ADR-011 E; each validated at load, allowed on one segment type only, keyword-only
    concentration: tuple[float, ...] | None  # one non-negative value per class, velocity_inlet only; None is a clean supply
    hepa_filtered: bool                # velocity_inlet only; default False
    deposition_surface: str | None     # wall only: floor, ceiling, wall or none; None lets the edge decide
    # ADR-012 C and I (ECR-002 step 6); keyword-only
    turbulence_intensity: float | None  # (0, 1); velocity_inlet that admits air, turbulence section present
    dissipation_length: float | None    # m, positive; l_e in eps = k^(3/2) / l_e; likewise
    # ADR-014 J (step 0b) and prompt 61's amendment; keyword-only, None on a domain-edge segment
    obstacle: str | None          # the obstacle a vent sits on
    face: str | None              # its face: top, bottom, left, right
    recirculate_from: str | None  # velocity_inlet vent only: the fixed-flow vent on the same obstacle it returns
```

A vent (`location: obstacle`, ADR-014 J) is a `velocity_inlet` (a cooling
discharge) or a `fixed_flow_outlet` (a process exhaust) on an obstacle face,
normal to it, with a required positive `velocity`; `u_velocity` and
`v_velocity` are refused on it (prompt 61: the obstacle layers read a face's
tangential velocity as zero). Refused at load, each naming the segment: an
`obstacle` no obstacle has or two share; a `face` not one of the four; a
missing `obstacle`, `face` or `velocity`; an extent outside the face's span or
empty, or given on the other axis; a face on the domain edge or with another
obstacle standing against it along the extent; two vents overlapping on one
face; a type other than the two; any vent key on a domain-edge segment; and a
`recirculate_from` that is not on a velocity_inlet, names no segment, names a
segment that is not a fixed-flow vent on the same obstacle, comes with a
`concentration`, or names an intake whose flow differs from the discharge's
(prompt 61b; the mesh checks the same on the covered faces, in
`boundary_vents.vent_runs`). An inlet vent states its turbulence keys with the section
present, as every inlet that admits air. That the extent covers a face of the
mesh is checked when the boundary is built.

`turbulence_intensity` and `dissipation_length` are required on every
velocity_inlet with a nonzero normal velocity when the turbulence section is
present, and refused on any other segment type, on a velocity_inlet whose
normal velocity is zero (a moving wall admits no air) and with the section
absent, each naming the segment; a bool, a string, None, NaN or a value out
of range raises.

A `fixed_flow_outlet` (ECR-002 step 3, ADR-012 D as amended 2026-10-08)
holds an outward normal velocity and zero tangential velocity. It takes an
optional positive finite `velocity` and refuses `u_velocity`, `v_velocity`,
`concentration`, `hepa_filtered` and `deposition_surface`, each naming the
segment. With no pressure_outlet in the file, at least one fixed-flow outlet
must state no velocity, and those share what the stated ones leave of the
discrete inflow at one face velocity; with a pressure_outlet, every fixed-flow
outlet must state its velocity. Both rules are checked at load; a remainder
that is zero or negative on the mesh is refused when the boundary is built.
Since step 0b (ADR-014 J) a file with no pressure_outlet whose fixed-flow
outlets all state their velocities loads when the stated outflow equals the
inflow on the configured extents to within 1e-9 relative (the closed box of a
discharge and an exhaust), and the boundary checks the same balance on the
mesh's faces.
Three further refusals at load (Alex, 2026-10-08, prompt 42b): a fixed-flow
outlet in a file with no velocity_inlet (the room's velocity scale comes from
what drives it in, and a room drawing make-up air through a pressure outlet is
the regime of GitHub issue 61, not supported); a `velocity` key on a
pressure_outlet, which would be ignored; and a blank `velocity` on a
fixed_flow_outlet, since "states none" is written by leaving the key out.

A `concentration` or `hepa_filtered` key on a segment that is not a
velocity_inlet, or on a velocity_inlet whose normal velocity is zero (a
tangential lid, a wall to the scalar layer), or a `deposition_surface` on one
that is not a wall, raises ValueError naming the segment; a `concentration`
list of the wrong length, a negative, NaN or infinite value, or a bool where
a number or a string is expected raises too. A key no segment accepts raises
naming the segment and the key. Two segments on one edge whose ranges overlap
in more than a point raise naming both; ranges meeting at one coordinate are
allowed, and the first in configuration order decides there (ADR-011 E,
amended 2026-10-03).

`u_velocity` and `v_velocity` are optional and only meaningful for
`type == "velocity_inlet"`. When either is present, both components are
read directly from the spec (missing component defaults to 0) and the
`velocity` magnitude field is ignored for decomposition. This supports
tangential inflow such as the moving lid in a lid-driven cavity. When
both are None, the `velocity` magnitude is decomposed normal to the
edge (positive inward).

### mesh.py --> staggered, boundary_staggered, momentum, pressure, scalar_scheme, scenarios, solver_staggered, solver_transport, turbulence, monitor

```
Mesh:
    x, y: ndarray (face coordinates, x[0] = 0 and x[nx] = width exactly)
    xc, yc: ndarray (cell centers, midpoints of their two faces)
    dx, dy: float (uniform spacing L / n; mean spacing on a stretched mesh)
    dx_cell, dy_cell: ndarray (cell widths, shapes [nx] and [ny])
    dx_face, dy_face: ndarray (center-to-center distance at each face, shapes
        [nx+1] and [ny+1]; wall-to-first-center at the two boundary faces)
    stretch_ratio_x, stretch_ratio_y: float (effective ratio, 1.0 uniform; with
        breakpoints the largest neighbour ratio)
    min_spacing_x, min_spacing_y: float (effective wall-adjacent width; with
        breakpoints the smallest width)
    is_uniform: bool (False on an axis with breakpoints, whose centres are the
        midpoints of the loader's faces; ADR-014 decision 11, step 6b)
    cell_type: ndarray[ny, nx] (FLUID=0, SOLID=1, BOUNDARY=2)
        # a cell is SOLID when its center lies in an obstacle's bounds, to within
        # OBSTACLE_EDGE_TOLERANCE (1e-9) of the cell's width on each edge, so an edge
        # drawn through a center does not depend on the center's last ulp
    obstacle_mask(obstacle: ObstacleSpec) -> ndarray[ny, nx] bool
        # the cells one obstacle makes SOLID, by that rule; cell_type and the vents'
        # faces (staggered.obstacle_face_inputs, ADR-014 J) both read it
    is_fluid(i: int, j: int) -> bool
    get_neighbors(i: int, j: int) -> list[tuple[int, int]]
```

### staggered.py --> boundary_concentration, boundary_staggered, boundary_vents, momentum, pressure, solver_staggered, solver_transport, turbulence; tests/test_constancy.py, tests/test_conservation.py

Internal to the solver (REQ-S07), except FaceVelocities, which is the transport solver's
input type (ADR-011 A, REQ-S13), and edge_cells and edge_cell_inputs, which both boundary
layers read.
Layout: u on vertical faces [ny, nx+1], v on horizontal faces [ny+1, nx],
p at cell centers [ny, nx].

```
u_shape(mesh), v_shape(mesh), p_shape(mesh) -> tuple[int, int]
allocate_fields(mesh) -> (u, v, p) zeroed, float64, contiguous
u_face_coordinates(mesh), v_face_coordinates(mesh),
cell_center_coordinates(mesh) -> (X, Y) 2D coordinate arrays
to_cell_centers(u, v) -> (u_c, v_c) each [ny, nx], plain two-face average
check_staggered_pair(u, v) -> None       # ValueError unless the two shapes describe one mesh
edge_cells(cell_type, edge) -> ndarray   # view of the cells behind an edge's faces, in face order
edge_cell_inputs(mesh, edge) -> (coordinates, solid)   # the two inputs coverage_along takes, derived
                                         # once for both boundary layers (REQ-S12.1)
obstacle_face_inputs(mesh, obstacle, face) -> ObstacleFace   # ADR-014 J, step 0b
    ObstacleFace: component ("v" top/bottom, "u" sides), rows, cols (int64, in order along
        the face), coordinates (xc or yc), widths, corner_rows, corner_cols (the tangential
        wall-stencil faces between two of the run's faces, wall_mu layout), corner_coordinates
        # the faces between the obstacle's cells (Mesh.obstacle_mask) and a non-SOLID cell on
        # that side, never a domain-edge face; every vent layer reads its faces from here
FaceVelocities: u [ny, nx+1], v [ny+1, nx]   # frozen, eq=False; float64, C-contiguous, read-only,
                                             # owning its data (ADR-011 A, REQ-S13)
    FaceVelocities.copy_of(u, v)             # owning read-only copies; the constructor refuses
                                             # anything else, a read-only view included
```

### boundary_registry.py --> boundary_staggered, boundary_concentration, boundary_vents, scenarios, turbulence

Configuration interpretation implemented once for every boundary imposition
layer (REQ-S12.1): the staggered velocity layer and the concentration layer.
Reads the config only; no mesh and no field. The layers hand coverage_along
the coordinates along an edge and the SOLID cells behind them, both from
staggered.edge_cell_inputs, so neither layer derives them on its own.

```
EDGES = ("bottom", "top", "left", "right")
ROOM_EDGE_OF_FACE: {top: bottom, bottom: top, left: right, right: left}
                                             # the domain edge an obstacle face plays to the room
                                             # (staggered.py's until ADR-014 step 2)
EdgeCondition: bc_type, u_prescribed, v_prescribed   # frozen
EdgeCoverage: name, spec, condition, solid           # frozen; UNCOVERED and BEHIND_SOLID are the segment-less values
covers(spec, edge, coordinate) -> bool       # same edge, inclusive range
condition_of(spec, edge) -> EdgeCondition    # magnitude decomposed inward, or explicit u/v;
                                             # fixed_flow_outlet: its stated velocity outward, zero if none
fixed_flow_condition(edge, speed) -> EdgeCondition
                                             # type FIXED_FLOW_OUTLET, normal component signed along the axis
                                             # for an outward speed, tangential zero
BoundaryRegistry:
    __init__(config: SimConfig)
    boundaries -> dict[str, BoundarySpec]
    spec(name) -> BoundarySpec               # KeyError if absent
    segment_at(edge, coordinate) -> (name, BoundarySpec) | None
        first covering segment in configuration order
    condition_at(edge, coordinate) -> EdgeCondition
        first covering segment in configuration order; no-slip wall when none
    coverage_along(edge, coordinates, solid) -> list[EdgeCoverage]
        one per point; a SOLID point is a wall with no segment; the one
        derivation of face coverage both boundary layers read (REQ-S12.1);
        ValueError if the two sequences differ in length
    vents() -> dict[str, BoundarySpec]       # ADR-014 J: the segments at location "obstacle"
    coverage_on(obstacle, face, coordinates) -> list[EdgeCoverage]
        the vents' coverage_along on staggered.obstacle_face_inputs' coordinates:
        first covering vent in configuration order, UNCOVERED (a wall) where none,
        the condition the vent prescribes on ROOM_EDGE_OF_FACE[face]
covers_face(spec, obstacle, face, coordinate) -> bool   # a vent on that face, inclusive range
OBSTACLE = "obstacle"                        # config.OBSTACLE_LOCATION
```

### boundary_staggered.py --> momentum, pressure, solver_staggered, turbulence

Direct imposition on the staggered layout (REQ-S12). Two deliverables kept
apart: an imposer for the normal components, which are storage locations on
the domain faces, and data for the tangential and pressure conditions, which
have no storage location on the wall. Nothing is written outside the domain
and nothing is written to p. Which segment covers each edge cell and corner
is read from the registry's coverage_along on staggered.edge_cell_inputs, not
decided here, and get_inlet_flux attributes each face by the segment name that
coverage gives it, so a face is counted for one segment at most.

```
StaggeredBoundary:
    __init__(mesh: Mesh, config: SimConfig)
    apply_normal_velocity(u, v) -> None
        writes u[:, 0], u[:, nx], v[0, :], v[ny, :] where the condition is
        Dirichlet (wall 0, inlet prescribed, fixed-flow outlet its resolved
        outward velocity), exactly; pressure outlet faces and every other
        entry untouched; ValueError on non-staggered shapes
    tangential_conditions() -> dict[edge, TangentialCondition]
        component ("u" on bottom/top, "v" on left/right), is_dirichlet [n+1],
        value [n+1], wall_distance = dy_face[0], dy_face[ny], dx_face[0] or
        dx_face[nx]; arrays read-only
        a fixed-flow outlet's tangential locations are Dirichlet zero
    pressure_outlets() -> dict[edge, PressureOutletCondition]
        is_outlet [n], pressure (gauge datum, 0.0); arrays read-only; a
        fixed-flow outlet is not a pressure outlet
    has_pressure_outlet() -> bool            # False when the only outlets are fixed-flow
    fixed_flow_velocities() -> dict[str, float]
        outward normal velocity per fixed_flow_outlet segment, configuration
        order, m/s: the stated value, or the equal share of the discrete
        inflow less the stated outflow over the faces the shared coverage
        gives the segments that state none (the face widths of the mesh, so
        outflow equals inflow to rounding on any mesh); a copy. __init__
        raises ValueError when those segments cover no face or the remainder
        is zero or negative, naming inflow, stated outflow and remainder
    get_inlet_flux(name) -> float            # sum of inward normal velocity times face width
    get_total_inlet_flux() -> float          # velocity inlets only; a fixed-flow outlet is not counted
    get_max_boundary_velocity() -> float     # the largest velocity the room is driven by: inlets and moving walls; an outlet is not counted
    wall_faces() -> dict[edge, EdgeWalls]    # ECR-002 step 6, the wall functions' faces
        EdgeWalls: cells [n] (the edge cell's face is a wall and the cell is not
        SOLID), corners [n+1] (at the tangential storage locations, from the
        same coverage, a point bounding a SOLID edge cell included); a wall is
        a face with zero normal velocity that is not an outlet, at rest or
        moving; read-only
    A SOLID cell on an edge is a wall on every query.
    # ADR-014 J, the equipment vents (step 0b)
    vent_runs() -> list[VentRun]             # one per vent, configuration order; a copy
        (boundary_vents.vent_runs as built once here)
    vent_faces() -> VentFaces                # boundary_vents.vent_face_masks of those runs
    apply_normal_velocity also writes every vent face's normal velocity; the inlet
    flux sums count a discharge (velocity times its faces' widths); the remainder
    rule counts an exhaust as a stated outlet; get_max_boundary_velocity counts a
    discharge; __init__ raises when a vent covers no face of the mesh, and when every
    outlet states its velocity, none is a pressure outlet and the stated outflow
    differs from the inflow on the faces by more than config.MESH_BALANCE_TOLERANCE
    (1e-12, beside config.BALANCE_TOLERANCE, 1e-9, the same rule on the configured extents)
```

### boundary_vents.py --> boundary_staggered, boundary_concentration, scenarios, turbulence

ADR-014 J's vent faces (step 0b), in their own module since step 2 (review 61
S2): the velocity, turbulence and concentration layers import it, and the
concentration layer no longer imports the velocity layer for them. Reads the
mesh and the registry; no field.

```
vent_runs(mesh, config, registry) -> list[VentRun]   # the one derivation of the vents' faces,
                                                     # read by the velocity, turbulence and
                                                     # concentration layers (REQ-S12.1)
    VentRun: name, spec, edge (boundary_registry.ROOM_EDGE_OF_FACE), component, rows, cols,
        widths, condition, corner_rows, corner_cols; normal (the stored normal velocity), is_inlet
    raises ValueError when a vent covers no face of the mesh, or a recirculating pair's flows
    differ on the faces by more than config.MESH_BALANCE_TOLERANCE
vent_face_masks(mesh, runs) -> VentFaces             # read-only bool masks, all False without vents
    VentFaces: normal_u [ny, nx+1], normal_v [ny+1, nx], tangential_u and
    tangential_v [ny+1, nx+1] in wall_mu's layout; any
```

### momentum.py --> pressure, solver_staggered, scalar_scheme (quick_face_values)

Momentum predictor on the staggered layout (REQ-S07, REQ-S09, REQ-S14): first-order
upwind implicit matrix with the QUICK minus upwind advective flux carried as
an explicit deferred-correction source, ``solver.momentum_sweeps``
under-relaxed Jacobi sweeps per call (default one) with the collocated
convention (diagonal divided by alpha_velocity, ``(1 - alpha) / alpha * a_P *
phi`` added to the source, held at the outer iterate over the sweeps). Since
ECR-002 step 4 (2026-10-08) it takes an optional cell viscosity field with
ADR-012 D's face rule and form b's stress source, the wall viscosity hook,
and the domain edge's wall stencil at obstacle faces. Since step 0b of
ADR-014 (2026-10-16) a vent face (StaggeredBoundary.vent_faces) is kept at
the value apply_normal_velocity wrote, where every other face of a SOLID cell
is predicted as zero; it stays not an unknown (a_p zero), so the pressure
correction puts no coefficient across it and leaves it as predicted, and its
flux enters the corrector's right-hand side and mass_imbalance as stored.
Bitwise the earlier path without vents.

```
quick_face_values(phi, nodes, left, faces, positive) -> face values
    quadratic through C, D and the next node upstream, Lagrange weights
    from the node positions; Leonard boundary form at the ends
MomentumPredictor:
    __init__(mesh: Mesh, config: SimConfig, boundary: StaggeredBoundary)
    momentum_coefficients(u, v) -> (MomentumCoefficients, MomentumCoefficients)
        a_p, a_s_plus, a_s_minus, a_t_plus, a_t_minus, b_boundary, b_deferred,
        each in the component's own shape; s is the component's axis
    predict(u, v, p, mu_eff=None, wall_mu=None, transient=None) -> MomentumPrediction
        transient (ADR-014 decision 3, built in step 6a, 2026-10-17): either
            (dt, u_old, v_old) for implicit Euler or (dt, (u_n, u_nm1),
            (v_n, v_nm1)) for BDF2, the latest level first; dt a finite
            positive float (bool and int refused), each level float64 of its
            component's staggered shape, finite. At every unknown face (a_p >
            0) w_0 rho V / dt joins a_p and -(w_1 phi_n + w_2 phi_(n-1)) rho V
            / dt joins b_boundary, V the centre-to-centre width times the cell
            height, weights IMPLICIT_EULER_WEIGHTS (1, -1) or BDF2_WEIGHTS
            (3/2, -2, 1/2); the returned a_p_u and a_p_v carry it, so the
            corrector's d does. Faces that are not unknowns get nothing.
            Implicit Euler is cylinder59.py's ImplicitEulerPredictor bitwise.
            None is the steady path bitwise, as mu_eff's None is
        mu_eff: dynamic effective viscosity per cell, Pa s, [ny, nx] float64,
            finite and positive in every non-SOLID cell, SOLID cells not read;
            None is the scalar path with air's mu, bitwise, and a uniform field
            equal to air's gives the same bytes. Transverse faces: harmonic
            across the row boundary (distance-weighted), then width-weighted
            across the two columns; a SOLID cell takes its non-SOLID
            neighbour's value; form b's stress source rides with b_deferred
        wall_mu: {"u": ndarray, "v": ndarray} or None, each float64 [ny+1, nx+1];
            entry [j, i] is the face through the corner (x[i], y[j]) that the
            component's wall stencil crosses, horizontal for u and vertical for
            v; read only at domain-edge faces whose tangential condition is
            Dirichlet and at obstacle faces, each beside an unknown, where it
            must be finite and positive. The coupled solve (ECR-002 step 6) passes
            the wall functions' viscosity over stencil_viscosity
        TypeError or ValueError on a malformed mu_eff or wall_mu, before any
            arithmetic
        u_star [ny, nx+1], v_star [ny+1, nx]: boundary columns and rows are
            the input values, faces of SOLID cells are zero
        a_p_u [ny, nx+1], a_p_v [ny+1, nx]: un-relaxed diagonal, positive
            exactly at the unknown faces and zero elsewhere, so a_p > 0 is
            the mask of correctable faces and d = A_face / a_p is defined
            precisely there (the step 5 contract)
    stencil_viscosity(mu_eff) -> {"u": ndarray, "v": ndarray}   # ECR-002 step 6
        wall_mu's layout: the viscosity predict(u, v, p, mu_eff) puts on each
        face the wall stencil reads, air's elsewhere; given back as wall_mu
        it changes no bit
    Reads tangential_conditions for the wall values and wall distances;
    boundary entries of u and v (Dirichlet from StaggeredBoundary, outlet
    extrapolation by the caller) are read as given and never written.
    Obstacle faces: a tangential unknown whose transverse neighbour bounds a
    SOLID cell takes the domain edge's wall stencil, the wall at the face
    half a cell away with value zero, and Leonard's boundary form in the
    QUICK correction; a neighbour face bounding SOLID on one side only (an
    obstacle corner) is a wall over its whole span.
    p is the solver's pressure. With the turbulence model on (step 6) it is
    the modified pressure p + (2/3) rho k of ADR-012 D. No datum correction
    is built for pressure outlets (Alex, 2026-10-08): the product room has
    none since ECR-002 step 3, and VAL-001, which has one, runs laminar.
```

### pressure.py --> solver_staggered; scripts/benchmark.py and tests/test_constancy.py (coefficients, mass_imbalance), tests/test_turbulence.py (mass_imbalance), scripts/stopping_probe.py and scripts/val001_order.py (PRESSURE_SOLVER_VERSION), scripts/benchmark.py, scripts/view_field.py and scripts/self_convergence.py (STAGGERED_METHOD)

Pressure correction on the staggered layout (REQ-S04; REQ-S08 as amended
2026-10-06, ADR-013). The right-hand side is the discrete divergence of u*
from the stored face velocities, with no interpolation and no compatibility
correction; walls contribute no coefficient (homogeneous Neumann by
absence); a pressure outlet is ``p' = 0`` at its face; a closed domain's
right-hand side is projected onto the range before the solve and p' is
pinned at the first FLUID cell after it, and p after the update, as the
collocated solver did. The solve is conjugate gradients, from p' = 0, to a
relative residual, a rounding floor or a reported iteration cap (ECR-003
step 1); since prompt 53 the preconditioner is a callable, since prompt 54
one V-cycle of multigrid.py's hierarchy built each correction by default or,
under pressure_preconditioner ``jacobi``, the diagonal. Built 2026-10-06; the departures
from ADR-013 D's draft are the two module-level functions and the result
type below, which the tests and the probes call directly, ZERO_SCALE,
flux_scale on the corrector, which the solver reads, and the refusal of an
open domain with a component no outlet reaches (review 37 S7), which D's
one-component check covered for closed domains only.

```
PRESSURE_SOLVER_VERSION = 3              # 1 was the weighted sweep, 2 the diagonal-
                                         # preconditioned CG, 3 the multigrid default (prompt
                                         # 54); scripts store it with saved solves and solve
                                         # again when it differs
STAGGERED_METHODS = {1: "staggered-jacobi", 2: "staggered-cg", 3: "staggered-mgcg"}
                                         # one label per version
STAGGERED_METHOD = STAGGERED_METHODS[PRESSURE_SOLVER_VERSION]   # the scripts import it;
                                         # a version without a label fails at import
RESIDUAL_FLOOR = 1e-13                   # times the flux scale F; the face arithmetic's rounding
ZERO_SCALE = 1e-30                       # guard on a zero inflow, shared with solver_staggered
PRESSURE_BLAS_THREADS = 1                # BLAS threads the CG loop may use, applied by
                                         # threadpoolctl (user_api="blas"); a constant, not a
                                         # key: docs/reports/blas_threads.md. The one
                                         # dependency ECR-003 added: threadpoolctl>=3.2
apply_operator(coefficients, x) -> [ny, nx]
    (A x)_P = a_P x_P - sum(a_nb x_nb); zero at a cell with no equation; the five
    terms in the order the probe of docs/reports/pressure_solver_ecr003.md used
jacobi_preconditioner(coefficients) -> Callable   # r -> r / a_P where a_P > 0, else 0;
                                         # the product the loop formed before prompt 53,
                                         # so the jacobi path is the same to the bit
multigrid_preconditioner(coefficients, project: bool) -> Callable
    builds multigrid.Multigrid(coefficients, apply_operator) once and returns its
    cycle; project (the closed domain) removes the result's mean over the cells
    with an equation, so the search directions stay in the range
conjugate_gradient(apply, precondition, f, rtol, floor, max_iter)
    -> ConjugateGradientResult
    preconditioned CG from zero; precondition is r -> M^-1 r, symmetric and
    positive definite on the range; stops when ||r||_2 <= max(rtol ||f||_2, floor) on the
    recursive residual, confirmed on the true residual f - A x formed once more; a
    failed confirmation restarts from the true residual and goes on; max_iter caps
    it; a zero f returns at once with no iteration; raises ValueError unless
    rtol is a number in [0, 1), floor a finite number of at least 0 and max_iter
    a positive int, a bool refused for each, or when the preconditioner's first
    result is not f's shape (until prompt 53 the second argument was the inverse
    diagonal itself, checked against f's shape); the loop
    runs inside a limit of PRESSURE_BLAS_THREADS BLAS threads and the process's
    setting is restored on leaving, by return or by exception
ConjugateGradientResult: x, iterations: int, reached_cap: bool,
    residual_norm: float,                # the true residual's 2-norm at exit
    products: int                        # every product with the operator: one per
                                         # iteration and one per true-residual check
PressureCorrector:
    __init__(mesh: Mesh, config: SimConfig, boundary: StaggeredBoundary)
        reads rho, alpha_pressure, max_pressure_iter, pressure_rtol and
        pressure_preconditioner; closed domain: raises ValueError if the cells with an equation (non-SOLID
        cells with a non-SOLID 4-neighbour) are not one connected component;
        open domain: raises ValueError if a component holds no outlet cell
        (a cell whose outlet face borrows a diagonal, p' = 0 in its row)
    needs_pin: bool, pin_cell: (j, i)    # unchanged
    flux_scale: float                    # F: rho times the inflow, or closed, rho times the
                                         # largest prescribed boundary velocity times the
                                         # longer side; the stopping rule's definition
    mass_imbalance(u, v) -> [ny, nx]     # rho [(u_e - u_w) dy + (v_n - v_s) dx], 0 at SOLID
    coefficients(a_p_u, a_p_v) -> PressureCoefficients
        a_p, a_e, a_w, a_n, a_s [ny, nx]; a_nb = rho d_face A_face with
        d = A_face / a_P where a_P > 0, zero across walls, inlets and SOLID
        faces; an outlet face borrows the nearest interior diagonal and
        sits in a_p with no neighbour
    correct(prediction: MomentumPrediction, p) -> PressureCorrection
        p' by CG from zero, preconditioned by one multigrid V-cycle per
        iteration or, under pressure_preconditioner jacobi, the diagonal, to
        ||r||_2 <= pressure_rtol ||b||_2 or ||r||_2 <= RESIDUAL_FLOOR flux_scale,
        r = b + A p' formed once more at exit and checked, or to
        max_pressure_iter iterations; closed domain: b projected onto the
        range (its mean over the cells with an equation removed), the stop
        read on the projected residual, p' pinned after; under multigrid the
        preconditioned vector's mean is removed the same way
        u [ny, nx+1], v [ny+1, nx]: u* - d (p'_(s+) - p'_(s-)) at correctable
            faces and outlet faces; walls, inlets and SOLID faces untouched
        p [ny, nx]: p + alpha_pressure p', pinned in a closed domain
        p_prime [ny, nx]
        iterations: int                  # CG iterations; renamed from sweeps
        reached_cap: bool                # stopped at max_pressure_iter
        products: int                    # the solve's operator products; the harness
                                         # counts its work in them
    The residual b + A p' is the corrected faces' mass imbalance cell by
    cell, to the face arithmetic's rounding (REQ-S04 as clarified).
```

### multigrid.py --> pressure

Additive-correction multigrid (Hutchinson and Raithby 1986) as the
preconditioner of the pressure correction's CG, ADR-013 decision 1's named
successor, built 2026-10-14 (prompt 53) as an option the solver key
pressure_preconditioner selects and made its default by prompt 54. NumPy only (decision 2); every operation is
a whole-array expression, one thread per cell on the GPU path, and the
coarsest level is one small dense product. It knows the five-point system
and nothing else of the solver: the caller hands it the coefficients and the
operator, pressure.apply_operator, which it applies on every level.

```
COARSEST_CELLS = 64        # coarsening stops at or below this many cells, or at a side of one
SMOOTHING_SWEEPS = 1       # nu of the V(nu, nu) cycle
SMOOTHER_FACTOR = 4/3      # omega = SMOOTHER_FACTOR / 2 = 2/3 on every smoothed level:
                           # every level is weakly diagonally dominant, so by Gershgorin
                           # lambda_max(D^-1 A) <= 2 and omega lambda_max <= 4/3 < 2
DOMINANCE_TOLERANCE = 1e-12  # rounding allowed in the finest system's dominance check
FivePointCoefficients      # Protocol: a_p, a_e, a_w, a_n, a_s [ny, nx]
Level: coefficients, active [ny, nx] bool, smoother = omega / a_P [ny, nx],
    weight: float                        # zero on the coarsest, which is not smoothed
Multigrid(coefficients, apply)
    levels: list[Level]                  # finest first; each coarser one groups 2x2 cells
                                         # (a lone cell at an odd edge alone)
    coarsest_inverse: [n, n]             # dense pseudo-inverse of the coarsest operator
    cycle(r) -> z [ny, nx]               # one V(nu, nu) from zero; linear, symmetric and
                                         # positive semi-definite; zero at cells with no
                                         # equation; r not modified
    raises ValueError unless the five arrays are two-dimensional and of one shape,
        and every row of the finest system has a diagonal at least the sum of its
        four couplings (weak diagonal dominance, the premise of the fixed weight)
coarsen(c, active) -> (coarse c of c's type, coarse active)
    the Galerkin product P^T A P of piecewise-constant aggregation: a coarse face
    coefficient sums the fine ones across that face; a coarse diagonal is the
    children's diagonals minus twice the couplings inside the group; a coarse cell
    has an equation when a child has one
restrict(r) -> P^T r       # the sum over each group
add_prolonged(x, z)        # x += P z in place
```

### solver_staggered.py --> tests/test_constancy.py, tests/test_conservation.py (face_velocities, the transport solver's input), time_integration; scripts/benchmark.py, scripts/view_field.py, scripts/stopping_probe.py, scripts/val001_order.py, scripts/self_convergence.py

Steady SIMPLE on the staggered layout, the solver of record and since
2026-10-02 the only solver (ADR-010; the collocated solver it was built
beside is at tag collocated-final, Retired modules below). One outer
iteration is MomentumPredictor.predict then PressureCorrector.correct,
keeping the corrected fields. The public shape below is what the harness
drives through one callback; its ``--method`` label names this solver and
refuses the retired one by name. It does not define compute_residual() or
solve_timestep(); the second is Phase 4's.

```
FlowState(u, v, p, k=None, eps=None, nu_t=None, stop_reason=None, outer=0)
    # frozen; read-only C-contiguous float64 copies, finite; u [ny, nx+1],
    # v [ny+1, nx], p and k, eps, nu_t [ny, nx]; k, eps, nu_t all or none
    # (turbulent); TypeError or ValueError at construction otherwise
SteadyCheckpoint(state, residual_history, velocity_steps, viscosity_steps,
                 rule_version, pressure_cap_hits)
    # frozen; len(residual_history) == state.outer
CAP_STOP = "max_simple_iter"   # the stop_reason of a solve that reached the cap
rule_version(config) -> int | None   # StaggeredSolver.rule_version without building a solver

StaggeredSolver:
    __init__(mesh: Mesh, config: SimConfig, boundary: StaggeredBoundary)
    solve_steady(on_iteration=None, *, eddy_viscosity=None) -> tuple[ndarray, ndarray, ndarray]
        u, v, p cell-centered, each [ny, nx], float64, contiguous
        eddy_viscosity: kinematic nu_t, m^2/s, [ny, nx] float64, finite and
            non-negative in every non-SOLID cell (the transport solver's
            convention), held for the solve; the predictor gets mu_eff = mu +
            rho nu_t (SOLID cells mu). None calls predict(u, v, p) as before,
            bitwise; a field of zeros is bitwise the same. TypeError or
            ValueError before the first iteration on a malformed field
            (ECR-002 step 4); refused (ValueError) with the turbulence section,
            whose model is the solve's one source of nu_t
        With the turbulence section (ECR-002 step 6, ADR-012 D's note of
            2026-10-09) the solve is coupled: each outer iteration predicts
            with mu + rho nu_t and the wall functions' wall_mu, corrects,
            steps k and eps on the corrected faces (pseudo-time), and relaxes
            nu_t by alpha_turbulence; it starts from the inlets'
            inflow-weighted k and eps; PositivityError stops it, naming the
            outer iteration. __init__ raises ValueError when no velocity inlet
            admits air. Without the section every call is the laminar one
    turbulence_state: TurbulenceState | None   # k, eps, relaxed nu_t of the last
                                # coupled solve, read-only; None otherwise
    Built in ADR-014 step 0 (prompt 60):
    solve_steady(..., initial: FlowState | None = None,
                 resume: SteadyCheckpoint | None = None)
        initial: the warm start (ADR-014 A). The faces and p copied from the
            state, then apply_normal_velocity writes this boundary's normal
            faces over them; with the turbulence section k and eps through
            KEpsilonModel.state, so nu_t is C_mu k^2 / eps and the state's
            nu_t is not read (the start docs/reports/probe59/warm59.py made by
            patching the two allocations, bitwise); the rule starts fresh.
            None is the start from rest, bitwise (a FlowState of rest and the
            inlets' uniform k and eps gives the same bits)
        resume: continues a solve (ADR-014 D): the faces, p, k, eps and the
            relaxed nu_t as they stood, residual_history, the rule's window
            (ErrorEstimateRule.restore) and pressure_cap_hits carried on, the
            outer count continued so max_simple_iter is the total; the
            uninterrupted solve with that cap, bitwise. Refused with initial,
            for a checkpoint whose solve converged, and under another
            rule_version
        Both: TypeError if not a FlowState / SteadyCheckpoint; ValueError
            before any iteration for another grid's shapes, k and eps given to
            a laminar solve or absent from a coupled one, k or eps not positive
            in a non-SOLID cell, or (resume) nu_t negative in one
        A solve whose fields went non-finite does not raise: it returns them
            as every solve did before this step and leaves flow_state and
            steady_checkpoint None, since a diverged state is neither a warm
            start nor a resume point (a warning names it)
    flow_state: FlowState | None      # the last solve's faces (face_velocities'
        # arrays), p, k, eps, the relaxed nu_t, stop_reason and outer count;
        # None before a solve completes and after one whose fields are not
        # finite, never an earlier solve's
    steady_checkpoint: SteadyCheckpoint | None   # the last solve's flow_state with
        # residual_history, the rule's window, rule_version and pressure_cap_hits;
        # None as flow_state is
    Built in ADR-014 step 3 (prompt 63):
    solve_steady(..., on_checkpoint: Callable[[SteadyCheckpoint], None] | None = None)
        called every config.checkpoint_interval outer iterations, counted from
            the solve's start (a resumed solve's from the checkpoint's outer),
            with the SteadyCheckpoint a solve capped there leaves, stop_reason
            None; not on the converging iteration, not when a field is not
            finite, never without the key; the solve is bitwise the same with
            or without it. io_manager.RunFile.write_steady_checkpoint is the
            writer step 4 hands it
    SteadyCheckpoint.eddy_viscosity_sha256: str | None = None
        # SHA-256 of the prescribed eddy_viscosity field's "<f8" bytes, None
        # without one; resume refuses (ValueError) a solve whose field's digest
        # differs, None against a digest included (ADR-014 D's second note)
    rule_version: int | None    # read-only: 3, 5 with the turbulence section
                                # (condition (e); 4 until 2026-10-11), None under
                                # velocity_step
    on_iteration: Callable[[IterationState], None] | None
        once per outer iteration with to_cell_centers of the corrected
        faces, p, the residual, and the corrector's iteration and product counts
    residual_history: list[float]
    reference_velocity: float   # F_ref / (rho h), h = max(x[nx]/nx, y[ny]/ny)
    last_pressure_iterations: int   # CG iterations of the last correction; reset at the
                                    # start of each solve (last_pressure_sweeps until 2026-10-06)
    pressure_cap_hits: int      # corrections of the last solve that stopped at
                                # max_pressure_iter; reset per solve; a warning at the first;
                                # the harness records it in every row
    stage_seconds: dict[str, float]  # "momentum", "pressure", "correct"; no flux stage;
                                     # "turbulence" too with the section
    last_mass_imbalance: ndarray [ny, nx]   # of the returned faces; observability only
    flux_scale: float | None    # read-only; the error_estimate rule's flux scale,
                                # kg/s per unit depth, the corrector's flux_scale;
                                # None under velocity_step
    converged: bool             # met its stopping rule, not the cap; reset per solve
    stop_reason: str | None     # "velocity_step_below_tol",
                                # "error_estimate_and_continuity" or "max_simple_iter"
    face_velocities: FaceVelocities | None   # ADR-011 A (REQ-S13): None until a solve
                                # completes, then set at the end of every solve, converged
                                # or not; read-only copies of the final faces;
                                # to_cell_centers of them is the return bitwise, their
                                # mass_imbalance is last_mass_imbalance bitwise; under
                                # error_estimate that imbalance meets REQ-S04's clauses
    solve_transient(dt, t_end, *, initial, step_tol, step_cap, on_step=None,
                    scheme="bdf2") -> FlowState
        # tier 2 (ADR-014 decisions 3 to 5), built in step 6a (2026-10-17);
        # laminar: refused (ValueError) with the turbulence section. dt,
        # t_end and step_tol finite positive floats, step_cap an int >= 1
        # (bools refused); t_end a whole number of steps of dt to a relative
        # 1e-9. initial is time level 0 (a FlowState of this grid without k
        # and eps; the boundary's normal velocities written over it). Each
        # step: the steady outer iteration (extrapolate the outlets, predict
        # with transient=, correct) until the largest cell-centred velocity
        # change over FLUID cells in one outer iteration is below step_tol
        # times get_max_boundary_velocity() (U, not reference_velocity), and
        # not on an outer iteration whose correction reached its cap. scheme
        # "bdf2": step 1 implicit Euler, steps n >= 2 BDF2 with the two
        # previous steps' faces; "implicit_euler" every step (the control).
        # A step at step_cap, or with a non-finite residual, raises
        # TransientStepError(message, step, steps): the failing record and
        # every record so far; flow_state and face_velocities are then None
        # and last_mass_imbalance is the failing step's last faces'. on_step(record,
        # FlowState) after each step that met its criterion (stop_reason
        # None, outer the run's total so far). Returns flow_state:
        # stop_reason TRANSIENT_STOP "transient_t_end", outer the run's
        # total; face_velocities and last_mass_imbalance of its faces;
        # steady_checkpoint None; residual_history empty; convergence_tol,
        # max_simple_iter and stopping_rule not read.
    solve_transient(..., initial=None, resume=None): exactly one; resume:
        TransientResume(state, previous, step) continues the march after step,
        numbered, timed and counted on, bitwise the uninterrupted march;
        refused at or past t_end's step, or BDF2 past step 0 without previous
        (step 6b, ADR-014 D tier 2)
    TransientStep(step, t, scheme, outer, residual_history, worst_imbalance,
                  pressure_cap_hits, pressure_products)
        # frozen; pressure_products the step's corrections' operator products
        # (step 6b, the harness's work count); t = step * dt; residuals
        # over the velocity scale; worst_imbalance the largest |cell
        # imbalance| over non-SOLID cells of the step's faces, kg/s per m
    transient_steps: list[TransientStep]   # the last solve_transient's,
                                           # failed step included; reset by each
    Walls and inlets are written once by apply_normal_velocity and never
    again; outlet faces are extrapolated (zero gradient) before every
    prediction and corrected by the corrector. Residual: largest change of
    cell-centered u, v over FLUID cells divided by reference_velocity, the
    definition every stored velocity-step row was taken under; F_ref uses
    the staggered layer's exact inlet flux.
    Stop under velocity_step (default): residual < convergence_tol, and not
    on an outer iteration whose correction reached max_pressure_iter: a
    truncated correction leaves the faces unbalanced while the step is
    small, so such a solve runs to max_simple_iter, unconverged, with
    pressure_cap_hits saying why (ADR-013 B). Under error_estimate:
    ErrorEstimateRule fed the largest change in m/s, scaled by
    get_max_boundary_velocity(), with flux_scale the corrector's, rho times
    get_total_inlet_flux() (closed: rho times that velocity times the longer
    side), never reference_velocity; a zero velocity scale raises at
    construction, naming stopping_rule; the continuity conditions refuse
    what a capped correction leaves on their own. With the turbulence
    section the rule is built with viscosity_condition=True and each update
    also takes the largest nu_t change over non-SOLID cells and
    viscosity_scale(mu / rho, nu_t, FLUID cells) of the iterate just
    computed (ADR-012 E, amended 2026-10-11).
```

### stopping.py --> solver_staggered; scripts/benchmark.py, scripts/self_convergence.py, scripts/stopping_probe.py, scripts/val001_order.py

The error_estimate stopping rule, with no solver dependency so it can be
tested on synthetic histories. REQ-S01 as clarified 2026-09-24, REQ-S04 as
clarified 2026-09-24 and 2026-09-30. Also IterationState, the snapshot the
solver hands its on_iteration callback once per outer iteration, moved here
on 2026-10-02 from the retired collocated solver's module (Retired modules
below): the module that defines when an outer iteration ends also defines
what each iteration reports.

```
IterationState:  # frozen, eq=False: identity only, since the fields are arrays
    iteration: int        # zero-based outer iteration index
    residual: float       # scaled velocity-change residual of this iteration
    pressure_iterations: int  # CG iterations of this iteration's pressure correction
                              # (pressure_sweeps until 2026-10-06; the position is kept)
    u, v, p: ndarray      # the solver's working fields, each [ny, nx], not
                          # copies; a callback reads them and never writes
    pressure_products: int  # that correction's products with the operator, its
                            # iterations and true-residual checks; added last on
                            # 2026-10-06, so no other field moved
ImbalanceSummary:  # frozen, keyword-only, read by name; kg/s per unit depth
    worst: float         # largest absolute per-cell imbalance
    absolute_sum: float  # sum of the absolute per-cell imbalances
    signed_sum: float    # sum of the signed ones: net mass flux out of the domain
viscosity_scale(nu: float, nu_t: ndarray, fluid: ndarray) -> float
    # nu + median(nu_t[fluid]), m^2/s: (e)'s scale, which the solver forms from
    # each outer iteration's relaxed nu_t over its FLUID cells (2026-10-11)
ErrorEstimateRule:
    __init__(velocity_scale, flux_scale, iteration_error_tol, mass_imbalance_tol,
             *, viscosity_condition=False)
        the four each positive and finite and not bool, else ValueError
        flux_scale: kg/s per unit depth
        viscosity_condition: bool, else TypeError; True applies (e). Until
            2026-10-11 the keyword was nu_scale, the molecular nu plus the
            largest inlet C_mu k^2 / eps, fixed per solve (version 4)
    version -> int   # 3 without (e), 5 with it; the solver reports it
    update(step: float, imbalance: Callable[[], ImbalanceSummary],
           viscosity_step=None, nu_scale=None) -> bool
        step: largest velocity change of one outer iteration, m/s
        imbalance(): the current field's ImbalanceSummary, from one
            evaluation; called only when (a) holds
        (a) step rho_hat / (1 - rho_hat) / velocity_scale < iteration_error_tol,
            rho_hat = exp of the least-squares slope of log(step) over the
            last RATE_WINDOW steps
        (b) worst < mass_imbalance_tol  (ECR-001 criterion 6, per cell)
        (c) absolute_sum / flux_scale < iteration_error_tol  (bounds the flux drift)
        (d) |signed_sum| < mass_imbalance_tol  (criterion 6, domain sum)
        (e) with viscosity_condition: viscosity_step rho_hat_nu / (1 - rho_hat_nu)
            / nu_scale < iteration_error_tol, the same fit on the largest nu_t
            change of each outer iteration, over the scale passed with that
            step; viscosity_step and nu_scale given exactly when (e) is on,
            else ValueError; nu_scale positive and finite, else ValueError
            before anything is recorded
        True when all four hold, and (e) when it is on; imbalance() is
            called only when (a) and (e) hold
    estimate_history: list[float]  # (a)'s left side per step; inf when none
    viscosity_estimate_history: list[float]  # (e)'s, likewise; empty with (e) off
    viscosity_scale_history: list[float]  # the nu_scale of each step; empty with (e) off
    window() -> (tuple[float, ...], tuple[float, ...])   # ADR-014 step 0: the last
        # RATE_WINDOW velocity and viscosity steps, oldest first; the second
        # empty with (e) off. The steady checkpoint carries them
    restore(steps, viscosity_steps=()) -> None   # seeds a rule that has taken no
        # step, so its stops continue another's bitwise; ValueError on a rule
        # that has stepped, a window longer than RATE_WINDOW, a step not a
        # finite non-negative float (bool refused), or viscosity steps that do
        # not match (e) and the velocity steps
RATE_WINDOW = 100  # module constant, not configuration
RULE_VERSION_WITHOUT_E = 3, RULE_VERSION_WITH_E = 5   # a rule's version (4 was (e) on
    # the inlet scale); RULE_VERSION was retired in ECR-002 step 6: scripts read the
    # version through the solver
```

### particles.py --> boundary_concentration, scenarios, solver_transport

```
ParticlePhysics:
    __init__(config: SimConfig)
    settling_velocity(size_class: int) -> float
    diffusion_coeff(size_class: int) -> float
    cunningham_correction(size_class: int) -> float
    deposition_velocity(size_class: int, surface: str) -> float
    hepa_efficiency(size_class: int) -> float
    # every method: TypeError for a bool or np.bool_ size_class, IndexError outside
    # the configured classes
```

### boundary_concentration.py --> scenarios, solver_transport

The registry's second reader (REQ-S12.1; ADR-011 E, amended 2026-10-03).
Derives the scalar condition at every face from the velocity type the shared
coverage gives, on the coordinates and SOLID mask staggered.edge_cell_inputs
derives for both layers, with the optional segment keys: `concentration` (one value per class,
velocity_inlet), `hepa_filtered` (bool, velocity_inlet),
`deposition_surface` (floor, ceiling, wall or none, wall; the edge decides by
default). Faces between a non-SOLID and a SOLID cell are walls of the
orientation the normal gives (ADR-011 D). Reads no concentration field and
writes none; imposes nothing, hands the solver data.

```
SURFACE_NONE = 0, SURFACE_FLOOR = 1, SURFACE_CEILING = 2, SURFACE_WALL = 3
SURFACE_CODES: dict[str, int]
EDGE_SURFACES: bottom floor, top ceiling, left and right wall   # unless deposition_surface overrides
ConcentrationFaces:                           # frozen, eq=False; every array read-only, _u [ny, nx+1], _v [ny+1, nx]
    inflow_u, inflow_v: float64              # concentration an inward flux carries; zero except at inlets
    deposition_u, deposition_v: float64      # deposition velocity at wall faces, domain and SOLID-adjacent;
                                             # zero elsewhere and on a "none" surface
    surface_u, surface_v: int32              # the surface code each depositing face is booked to
    settling_v: bool                         # horizontal faces between two non-SOLID cells; no settling_u
    # ADR-014 J (step 0b), keyword-only, defaults meaning no vent
    vent_u, vent_v: bool | None              # the vent faces (faces of a SOLID cell that carry a flux)
    recirculation: tuple[Recirculation, ...] # the discharges that return their intake's air
Recirculation:                               # frozen, eq=False; prompt 61's amendment to ADR-014 J
    intake_u, intake_v, discharge_u, discharge_v: bool   # face masks of the two vents
    passed: float                            # 1 - hepa_efficiency(k) when the discharge is hepa_filtered, else 1
ConcentrationBoundary:
    __init__(mesh: Mesh, config: SimConfig, physics: ParticlePhysics, registry: BoundaryRegistry)
        ValueError if physics and config disagree on the class count
    faces_for(size_class) -> ConcentrationFaces   # IndexError outside the configured classes;
                                                  # TypeError for a bool or non-int
        inlet (nonzero normal velocity): concentration[k], times 1 - hepa_efficiency(k)
            when hepa_filtered; 0 with no key
        zero-normal velocity_inlet (a lid): a wall with the edge's surface, no inflow
        outlet: nothing carried in (reversed flow brings clean air)
        wall: deposition_velocity(k, surface); SOLID edge cell: nothing
        obstacle faces: floor above, ceiling below, wall beside
        vents (from boundary_vents.vent_runs): a discharge's faces are inlet faces
            (concentration[k], HEPA-reduced, 0 with no key or with recirculate_from), an
            exhaust's outlet faces; neither deposits (SURFACE_NONE on every vent face)
```

### scalar_scheme.py --> solver_transport, turbulence

Built (prompt 35, ECR-002 step 1) by moving the transport solver's face
value, advective flux and implicit solve out of TransportSolver into module
functions, so that the k-epsilon model takes the same scheme by import without
importing the particle solver (a departure from ADR-012 I, which named
solver_transport). The transport gate's fields are bitwise those of main
(results/builder35/). The implicit solve gained what turbulence needs:
per-face conductances, a cell sink in the diagonal, a step per cell, and an
optional mask of cells held at their C*, the k-epsilon wall cells' eps; with
the mask None the transport gate's hashes are unchanged. ECR-002 step 7
(prompt 51) gave it a method: Jacobi, the default and the transport solver's,
or diagonal-preconditioned conjugate gradients, the k-epsilon model's, with a
fallback to Jacobi from C* when a CG solve reaches its cap or leaves a value at
or below zero in a cell it solves for (Alex, 2026-10-12). The Jacobi path's
bits are unchanged (a 240-system battery and the laminar hashes against main,
results/builder51/; docs/reports/turbulence_cg_solve.md). ADR-016 (prompt 78)
gave it the leftover, `dt sum_P r_P` of the returned field, in ImplicitResult,
and the optional `leftover_bound`, a second clause of the stop the transport
solver uses; absent, the stop is the max-norm one, bit for bit, which the
k-epsilon solves keep (tests/test_conservation_budget.py::TestWithoutTheBound).

```
Axis:                     # frozen; one advection direction, that axis last
    nodes, faces, left, solid_ext
mesh_axes(mesh) -> (Axis, Axis)
    the x axis for [ny, nx] fields and the y axis for transposed [nx, ny] fields
limited_face_values(c_up, c_c, c_d, quick) -> ndarray
    c_c + psi(r) (c_d - c_c) / 2, psi = max(0, min(2r, (1 + 3r) / 4, psi_quick, 2)),
    r = (c_c - c_up) / (c_d - c_c), psi_quick = 2 (quick - c_c) / (c_d - c_c); c_c where
    c_d == c_c
advective_flux(c, flux, inflow, axis, upwind, vents=None) -> ndarray
    c [nt, ns], flux and inflow [nt, ns+1]; flux times the face value: the inflow
    value at a domain face whose flux enters, the adjacent cell at one it leaves,
    the limited QUICK value (C_C with upwind) inside; a far node in a SOLID cell
    reads as the upstream value. The caller zeroes the flux of every face that
    carries none. vents (ADR-014 J), bool [nt, ns+1]: interior faces of a SOLID
    cell that carry a flux; the inflow value where it enters the room from the
    SOLID side, the room cell's value where it leaves, no stencil. None is the
    arithmetic without the argument, bit for bit.
JACOBI = "jacobi", CONJUGATE_GRADIENT = "cg", IMPLICIT_METHODS = (JACOBI, CONJUGATE_GRADIENT)
SCALAR_BLAS_THREADS = 1    # the BLAS pool the CG loop runs in, as pressure.py's
ImplicitResult:           # frozen
    field: ndarray, method: str, iterations: int, converged: bool,
    fallbacks: int, fallback_sweeps: int, leftover: float
    # iterations: Jacobi sweeps, or CG iterations (true-residual checks not
    # counted); fallbacks 1 when a CG solve fell back to Jacobi, its sweeps in
    # fallback_sweeps; converged is the returned field's (the fallback's if any)
    # and means the whole stop held, the bound's clause included; leftover
    # (ADR-016) is dt times the sum over the cells of the returned field's
    # residual b + sum_f G_f C_N - a_P C (zero in SOLID and held cells), the
    # sum of dt r with a per-cell dt, 0.0 with nothing to solve: what the
    # unfinished solve took from the total beyond the sink, in units of V C
implicit_step(c_star, volume, dt, g_u, g_v, diagonal, solid, tol, max_iter,
              held=None, method=JACOBI, leftover_bound=None) -> ImplicitResult
    (V / dt + sum_f G_f + D_P) C_P - sum_f G_f C_N = (V / dt) C*, until the
    largest residual over the non-SOLID, unheld cells is at most tol times the
    largest |b| over all cells and, with leftover_bound, abs(leftover) of that
    iterate is at most leftover_bound, or max_iter. The leftover is formed only
    once the max-norm part holds, from the residual that test read (under CG
    the true residual), and never formed twice; leftover_bound None is the
    max-norm stop alone, bit for bit, and an infinite bound accepts every finite
    leftover; ValueError on a negative or NaN bound, TypeError on a bool one.
    dt a float or [ny, nx] (not read in a SOLID cell, where it may be infinite); g_u
    [ny, nx+1] and g_v [ny+1, nx] the face conductances, zero where nothing
    diffuses; diagonal [ny, nx] the non-negative sink; SOLID cells held at zero;
    held [ny, nx] bool or None, cells kept at their C* exactly (a Dirichlet row,
    the limit of a dominant diagonal) whose neighbours read it. ValueError on a
    method not in IMPLICIT_METHODS. With no conductance and no sink it returns C*
    itself, zero iterations, under either method.
    jacobi: sweeps from C*; non-negative C* gives a non-negative result at any
    step and at the cap.
    cg: from C*, SOLID and held cells not unknowns; the stop tested on the
    recursive residual and confirmed on the true one, restarting from it if the
    confirmation fails (pressure.py's loop is not shared: its start and stop
    would have to become parameters). A solve that reaches max_iter, or ends
    with a value at or below zero in a cell it solves for, is discarded and
    solved by Jacobi from C* with the same tol and max_iter: the result is then
    the jacobi path's, bit for bit, so non-negative C* again gives a
    non-negative result. For fields positive in every solved cell (k and eps).
```

### turbulence.py --> solver_staggered; tests/test_turbulence.py, tests/test_decaying_turbulence.py, tests/test_wall_functions.py, tests/test_coupled_solve.py, tests/test_turbulent_channel.py

Built in ECR-002 step 1 (prompt 35) from ADR-012 A and C: k and eps advanced on
a prescribed face field, no coupling to momentum. Per unit density, so nu_t is
kinematic (REQ-S14's mu_t is rho nu_t). One step: advection by the shared
scheme with the configured face value, forward Euler (plain upwind by default,
the UMIST-limited QUICK value under `advection_scheme: umist`; ADR-012 C's note
of 2026-10-10, prompt 48); explicit growth from
the previous iterate (P = nu_t S^2, C_1 (eps / k) P, and RNG's R where it is
negative); one implicit solve per quantity with diffusion and the decay (eps / k;
C_2 eps / k and RNG's positive R over eps) in the diagonal, from the previous
iterate. Nothing is clipped. Strain: du/dx and dv/dy face differences, du/dy and
dv/dx at the four corners averaged to the centre, the edge's tangential velocity
at a domain edge and zero at an obstacle face read at the corner, so a no-slip
wall gives the full shear; a face beside a SOLID cell carries no air and reads as
zero in the face differences too, as in the rate and the advection (prompt 35b). The face diffusivity is the distance-weighted harmonic
mean of nu + nu_t / sigma across the face, ADR-012 F's rule for the transport
diffusivity, so k, eps and the particles use one rule. Constants sourced in
results/builder35/constants.md; RNG's C_mu 0.0845 by Alex's decision of
2026-10-05, the preprint printing "C_mu ~ 0.085".

Departures from ADR-012 I's draft:
1. The shared scheme is `scalar_scheme.py`, not functions imported from
   `solver_transport.py`: a flow-side model importing the particle solver would
   invert the layers.
2. The boundary values are a TurbulenceConditions the caller builds and passes
   to `step` every step, not a StaggeredBoundary given at construction: step 6's
   wall-function values change every outer iteration. So the constructor takes
   `(mesh, config)` and `initial` takes the uniform values it starts from.
3. The conditions carry the edges' tangential velocities, which a moving wall
   needs for its corner shear; step 6 fills them from the staggered boundary
   layer, which owns them.
4. The face diffusivity is ADR-012 F's harmonic mean, which the draft did not
   state. The eps of a wall cell is held exactly, by a mask in implicit_step,
   the limit of ADR-012 C's dominant diagonal.
5. `wall_viscosity` is not a KEpsilonModel method. Step 6 (prompt 45) built the
   wall functions as `TurbulenceBoundary`, constructed from the mesh, the
   configuration and the staggered boundary layer, which returns the wall
   viscosity in `wall_mu`'s layout and builds each step's conditions (ADR-012
   I's note of 2026-10-09).

```
VariantConstants:          # frozen: c_mu, c_1, c_2, sigma_k, sigma_e, eta_0, beta
VARIANTS = {"standard": (0.09, 1.44, 1.92, 1.0, 1.3), "rng": (0.0845, 1.42, 1.68, 0.7194,
            0.7194, eta_0 4.38, beta 0.012)}   # module constants, not configuration
PositivityError(RuntimeError):   # .minimum, the least value over non-SOLID cells
TurbulenceState:           # frozen, eq=False; [ny, nx] float64, read-only, SOLID zero
    k, eps: positive and finite in every non-SOLID cell
    nu_t: kinematic, m^2/s, non-negative and finite in every non-SOLID cell;
        state() builds C_mu k^2 / eps, a caller may build a state with another
        such field (step 6's under-relaxed nu_t)
TurbulenceConditions:      # frozen, eq=False; built by the caller for each step
    inflow_k_u, inflow_eps_u [ny, nx+1]; inflow_k_v, inflow_eps_v [ny+1, nx]   # float64,
        read on the domain faces whose flux enters; positive there
    tangential_bottom, tangential_top [nx+1]; tangential_left, tangential_right [ny+1]
        # the edge's own tangential velocity at the corners along it, m/s
    eps_held, production_given: [ny, nx] bool, non-SOLID cells only
    eps_wall: [ny, nx], positive where held; production: [ny, nx] m^2/s^3, >= 0 where given
    uniform(mesh, k, eps) -> TurbulenceConditions   # edges at rest, nothing held or given
StepTerms:                 # frozen, eq=False; per cell, per unit density
    production, rng_r, growth_k, growth_eps, decay_k, decay_eps
KEpsilonModel:
    __init__(mesh, config)   # ValueError without config.turbulence; reads its
                             # advection_scheme for step 1's face value
    constants: VariantConstants
    initial(k: float, eps: float) -> TurbulenceState   # uniform; TypeError on a bool,
                                                       # ValueError unless positive, finite
    state(k, eps) -> TurbulenceState   # checked copies with nu_t; ValueError on a shape or a
                                       # value not positive and finite in a non-SOLID cell
    eddy_viscosity(k, eps) -> ndarray  # C_mu k^2 / eps, kinematic, SOLID zero
    strain_squared(faces, conditions) -> ndarray       # 2 S_ij S_ij, 1/s^2
    terms(state, faces, conditions) -> StepTerms       # what a step adds and decays
    pseudo_time_step(faces) -> ndarray
        cfl / (max(|u_w|, |u_e|) / dx + max(|v_s|, |v_n|) / dy) per cell over the faces with
        a flux; a cell at rest and every SOLID cell take the largest finite value; ValueError
        when no non-SOLID cell moves (the step has no value there; pass a true-time dt)
    step(state, faces: FaceVelocities, conditions: TurbulenceConditions, dt=None)
            -> TurbulenceState
        dt None: the pseudo-time step; a float: one true-time step for every cell, ValueError
        above cfl / the largest cell rate, TypeError on a bool. Every check before any
        arithmetic: the state's shapes, k and eps positive and finite, nu_t non-negative
        and finite in non-SOLID cells and all three zero in SOLID ones (ValueError);
        the faces' shapes and finiteness; the conditions. Raises PositivityError unless k and eps are positive and finite at
        every non-SOLID cell after the step (REQ-S15).
    last_iterations: tuple[int, int]  # CG iterations of the last k and eps solves (prompt 51)
    last_fallbacks: tuple[int, int]   # 1 where that solve fell back to Jacobi (a warning)
    solves_converged: bool         # both met tol within max_iter, the fallback's where there
                                   # was one (a warning otherwise)
# ECR-002 step 6 (ADR-012 B and C): the wall functions and the coupled solve's boundary data
KAPPA = 0.41, E_WALL = 9.793           # module constants (Launder and Spalding 1974)
log_law_floor(kappa, e) -> float       # the root of kappa y = ln(E y) above 1 / kappa
Y_STAR_FLOOR = log_law_floor(KAPPA, E_WALL)   # 11.528, computed, never typed
wall_viscosity(k_p, y_p, c_mu, rho, nu) -> ndarray
    rho C_mu^(1/4) k_p^(1/2) kappa y_p / ln(E max(y*, y*_0)), Pa s; mu exactly at
    y* = y*_0, mu y* / y*_0 below it
inflow_values(intensity, normal_speed, dissipation_length) -> (k, eps)
    k = 1.5 (I |u_n|)^2, eps = k^(3/2) / l_e (no C_mu^(3/4))
TurbulenceBoundary:
    __init__(mesh, config, boundary: StaggeredBoundary)   # ValueError without the section
    # ADR-014 J (step 0b): a vent is not a wall. wall_faces drops the stencil faces over a
    # vent's span (StaggeredBoundary.vent_faces' tangential masks), wall_cells drops a vent
    # face as a cell's wall side, a discharge's faces carry inflow_values in the conditions'
    # inflow arrays and count as inlet faces for initial_values, and an exhaust's carry the
    # room cell's values (nothing enters). KEpsilonModel reads the vents from
    # boundary_vents.vent_runs: their faces carry flux in the advection, the rate and
    # the strain; no diffusion crosses them.
    wall_faces: dict["u" | "v", ndarray]   # bool [ny+1, nx+1], read-only: the faces
        that take a wall function, every wall (zero normal velocity, not an
        outlet) beside an unknown and every obstacle face
    wall_cells: ndarray                    # bool [ny, nx], read-only
    wall_viscosity(k, elsewhere) -> dict   # wall_mu: mu_w on wall_faces, y_P the
        unknown's half cell, k_P the mean of its two cells; elsewhere's values
        on every other face
    conditions(state, faces) -> TurbulenceConditions
        inflow k and eps per inlet face, the adjacent cell's elsewhere; the
        edges' tangential velocities (the adjacent face's at a pressure
        outlet); eps held at C_mu^(3/4) k^(3/2) / (kappa y_P) and the
        production (tau_w / rho) u_k / (kappa y_P) in every wall cell, a
        cell with several wall faces taking their mean
    initial_values() -> (k, eps)           # inflow-weighted means over the inlet faces
        raises ValueError when no velocity inlet admits air
        (largest_inlet_eddy_viscosity, condition (e)'s inlet scale until
        2026-10-11, removed 2026-10-16 with its tests, ADR-014 I)
```

### solver_transport.py --> io_manager, time_integration; the Phase 3 tests (the monitor reads the fields the march hands it, with no import)

Built (PR 32) from ADR-011 B, C, D and F. Finite volume on the cell-centred
field, advected by the face velocities of REQ-S13: the flux through a face
is the stored face velocity times the face length times a face
concentration, QUICK's quadratic bounded by the UMIST limiter, with C_C where
the downstream difference is zero. The face value, the advective flux and the
implicit solve are scalar_scheme.py's (prompt 35); this module hands them the
class's fluxes, conductances and deposition sink. Forward
Euler advection at cfl_number; backward Euler diffusion and deposition by
Jacobi to diffusion_tol within max_diffusion_iter. Non-negative and bounded
(REQ-T12). An inflow face carries the inlet value as Leonard's boundary node
at the face; an outflow face the upwind cell; a face between a non-SOLID and
a SOLID cell, and a domain face behind a SOLID edge cell, carries no
advective flux whatever velocity it holds; a far-upstream node in a SOLID
cell reads as the upstream value. Settling is subtracted on the faces
settling_v marks and nowhere else; v_ext is added on the interior faces
between two non-SOLID cells, both components. Given an eddy viscosity field,
the diffusivity of an interior face between two non-SOLID cells is the
Brownian coefficient plus nu_t / Sc_t, the face value of nu_t the
distance-weighted harmonic mean of the two cell values, zero when either is
(REQ-T13); no other face and no other term changes. Measured in
tests/test_diffusion.py (VAL-003), tests/test_advection.py (VAL-004),
tests/test_constancy.py (VAL-012), tests/test_smith_hutton.py (VAL-013),
tests/test_conservation.py (VAL-007) and tests/test_sealed_box.py (VAL-014).
The conservation budget (ADR-016, prompt 78): each step books the implicit
solve's leftover as the budget's own term, gives the solve the share
`leftover_share * conservation_limit * S_n * dt / t_end` of REQ-T05 (S_n the
class's particles supplied with the step's inflow and source booked), and
raises ConservationBreachError after a step that takes the accumulated
leftover to conservation_limit times the supply; tests/test_conservation_budget.py
and tests/test_time_integration.py::TestConservationBudget.

```
OBSTACLE = "obstacle"
DEPOSIT_SURFACES = ("floor", "ceiling", "wall", "obstacle")   # MassBudget.deposited's keys

ParticleProperties(Protocol):   # what the solver reads of a particle model
    settling_velocity(size_class) -> float
    diffusion_coeff(size_class) -> float
ScalarConditions(Protocol):     # what the solver reads of a boundary layer
    faces_for(size_class) -> ConcentrationFaces

TransportSolver:
    __init__(mesh, config, physics: ParticlePhysics | ParticleProperties,
             boundary: ConcentrationBoundary | ScalarConditions)
        ValueError without config.transport, or when a class's ConcentrationFaces
        is not shaped for the mesh, not float64 / int32 / bool as the
        boundary_concentration contract names, or holds a value that is not
        finite or a negative inflow or deposition velocity. Reads
        physics.settling_velocity(k), physics.diffusion_coeff(k) and
        boundary.faces_for(k) for every class at construction, and nothing else
        of either; ParticlePhysics and ConcentrationBoundary are the production
        types, and validation/transport_cases.py hands stand-ins.
    stable_dt(faces: FaceVelocities, size_class, v_ext=None) -> float
        cfl_number / max over non-SOLID cells of (max(|u_w|, |u_e|) / dx_cell
        + max(|v_s|, |v_n|) / dy_cell), the face velocities masked on faces that
        carry no flux and carrying the class's settling increment and v_ext;
        inf when nothing moves. TypeError for a bool or non-int size_class,
        IndexError outside the configured classes, ValueError on a shape or a
        face value that is not finite.
    solve_timestep(C_k, faces, size_class, dt, v_ext=None, sources=None, *,
                   eddy_viscosity=None) -> ndarray
        C_k [ny, nx] not modified; v_ext FaceVelocities-shaped per-class drift or
        None (zero; REQ-T06, ADR-007); sources [ny, nx] non-negative rate of the
        class or None (zero), added as sources * dt after the advection update
        and before the implicit solve, sum(sources * V) * dt booked;
        eddy_viscosity (keyword-only) [ny, nx] float64 nu_t in m^2/s, kinematic,
        or None (the laminar path, bitwise; REQ-S16). With it, every interior
        face between two non-SOLID cells diffuses with D_B + nu_f / Sc_t, where
        nu_f = (d_P + d_E) / (d_P / nu_P + d_E / nu_E), d_P and d_E the
        distances from the face to the two cell centres, and zero when either
        cell's value is zero; Sc_t is config.transport.turbulent_schmidt. The
        conductance is (D_B + nu_f / Sc_t) A_f / d_f, formed once per call. Every
        other face (domain faces, faces next to a SOLID cell) keeps conductance
        zero, so a wall face's flux and deposition keep the Brownian rule
        (ADR-012 decision 7); the advection, settling, deposition, sources,
        budget and stable_dt do not read it. Values in SOLID cells are not read;
        TypeError for a bool or non-int size_class or a bool dt (a bool, an
        np.bool_ or a 0-d bool array), or an eddy_viscosity that is not a
        float64 ndarray; IndexError
        outside the configured classes; ValueError if dt is not finite and
        positive or exceeds stable_dt, a shape differs, C_k, faces, v_ext or
        sources holds a value that is not finite, a source is negative or
        sits in a SOLID cell, an eddy viscosity is negative or not finite in a
        non-SOLID cell, or one is given with transport.turbulent_schmidt absent.
        Every check runs before any arithmetic, so a refused call leaves the
        budget untouched.
        returns the new field, [ny, nx], float64, contiguous, SOLID cells zero;
        updates budget[size_class] from the fluxes and sources applied and the
        implicit solve's leftover (ADR-016): the solve is handed
        leftover_bound = leftover_share * conservation_limit * S_n * dt / t_end,
        evaluated in that order, S_n = initial + inflow + source with this
        step's inflow and source booked and t_end config.t_end; after the step,
        ConservationBreachError when budget.leftover is not zero and
        abs(budget.leftover) >= conservation_limit * S_n (the budget holds the
        step, the field is not returned)
    budget: list[MassBudget]        # one per class, written here only
    restore_budgets(budgets: Sequence[MassBudget]) -> None   # ADR-014 step 3:
                                    # sets budget whole to copies of a
                                    # checkpoint's, one per class; TypeError for
                                    # a non-MassBudget, ValueError for the wrong
                                    # count, deposited keys other than the four
                                    # surfaces or a leftover None (written before
                                    # ADR-016: the bound cannot be carried across);
                                    # solve_timestep books onto them
    last_diffusion_sweeps: int      # Jacobi sweeps of the last implicit solve
    last_leftover: float            # its ImplicitResult.leftover
    last_leftover_bound: float      # the share it was given
    diffusion_converged: bool       # whether its stop held within the cap: the
                                    # max-norm test and the leftover within its share
                                    # (a warning naming the cap is logged when it
                                    # did not). diffusion_tol is relative: the
                                    # solve stops when the largest cell residual
                                    # of the implicit system is below it times
                                    # the largest right-hand side (V / dt) C*.

MassBudget:                         # dataclass; particles per metre of depth
    initial: float | None           # in_domain of the first field stepped
    inflow, outflow, source: float  # cumulative; inflow and outflow count the vent faces
                                    # (ADR-014 J): a discharge in, an exhaust or intake out
    deposited: dict[str, float]     # by floor, ceiling, wall, obstacle
    current: float | None           # in_domain of the field the last step returned
    leftover: float | None          # cumulative ImplicitResult.leftover (ADR-016);
                                    # 0.0 at construction, None when unknown (read
                                    # from a run file written before the term)
    in_domain(C_k, mesh) -> float   # static; sum(C V) over non-SOLID cells
    residual() -> float             # initial + inflow + source - outflow - deposited
                                    # - leftover - current, closed to rounding with
                                    # every term booked; leftover None leaves it out,
                                    # the residual such a budget always had
    supplied() -> float             # initial + inflow + source
    relative() -> float             # residual over supplied()
    leftover_relative() -> float    # leftover over supplied(), what REQ-T05's
                                    # limit is set against; ValueError when the
                                    # leftover is unknown
                                    # all ValueError before the first step, and the
                                    # two ratios ValueError when nothing was supplied

ConservationBreachError(RuntimeError):   # ADR-016: size_class, leftover, supplied,
                                    # limit; raised by solve_timestep, reported by
                                    # scripts/run_scenario.py with exit 1

FieldHistory:                       # output contract for Phase 7's animation
    __init__(every: int)            # every = config.output_interval; TypeError on a
                                    # non-int, ValueError when not positive
    every: int
    record(step: int, t: float, fields: dict[int, ndarray]) -> None
                                    # called by time_integration once per step; copies
                                    # every class field when step % every == 0
    frames: list[tuple[int, float, dict[int, ndarray]]]
    save(path) -> None              # npz: steps [n] int64, times [n] float64, C_<k>
                                    # [n, ny, nx] per class; ValueError with no frames
                                    # or when frames carry different classes
```

### monitor.py --> time_integration, placement; scripts/run_scenario.py; tests

Built at ADR-015 step 2 (prompt 73), from ADR-015 C (accepted 2026-10-30). It replaces the
development plan's draft (`update(C_fields, t)`, `get_alerts`, `get_detection_latency`): the
monitor reads the cell containing each sensor every step by ADR-014 C's rule, and the march
calls it (time_integration's block). Section H's `ArrivalTracker` and the plan's
contaminating events joined it at step 3 (prompt 74). It imports config, mesh and, since step
3, io_manager for `ArrivalRecord`, the return type section H gives `record` (section H's
dependency line, monitor -> config, mesh, predates that contract); the run file's alert table
is still built from `alerts` in time_integration (`alert_table`).

```
SENSOR_FACE_RTOL                                   # moved here from time_integration (re-exported there)
sensor_cells(config, mesh) -> tuple[(j, i), ...]   # moved here: ADR-014 C's rule, ValueError on SOLID
Alert: sensor (name), size_class, step_on, t_on, reading_on, step_off, t_off (None while open),
       peak, peak_t; is_open                       # frozen; the peak from step_on to the step
                                                   # before step_off, its first time
AlertMonitor(config, mesh)                         # the sensors' cells, the names, the class thresholds,
                                                   # the channels (config.channel_classes);
                                                   # ValueError with no sensor, no threshold for a
                                                   # class (class_thresholds) or a SOLID sensor cell
    names -> tuple[str, ...]; thresholds -> np.ndarray [channels] (a copy; channel k's is
                                                   # class k's); channels -> the classes each sums
    update(step, t, fields) -> tuple[Alert, ...]   # reads every sensor of every class and sums the
                                                   # channels (prompt 81: channel k is class k and
                                                   # every larger class, ADR-015 C amended
                                                   # 2026-11-14); returns the alerts this step opened
                                                   # or closed, by channel then sensor; opens at a
                                                   # channel reading at or above its threshold,
                                                   # closes at the first below; Alert.size_class and
                                                   # reading_on name the channel and its sum; fields
                                                   # read, never written (REQ-A06). TypeError for a
                                                   # non-int step (a bool) or a non-real t;
                                                   # ValueError unless step and t are above the last
                                                   # update's, t finite, the classes 0 to n - 1 on the
                                                   # mesh's shape, every reading finite
    update_from_readings(step, t, readings, channels) -> tuple[Alert, ...]
                                                   # (ADR-017 E, prompt 96) the same update on the
                                                   # readings [classes, sensors] and channels
                                                   # [channels, sensors] the core's march returns per
                                                   # step (copied, never written), so the march does
                                                   # not stop each step for the monitor; it reads the
                                                   # channels it is handed, not a sum of its own; given
                                                   # what update would form from the fields it opens
                                                   # and closes the same alerts and leaves the same
                                                   # state bit for bit; the same step and time
                                                   # refusals, ValueError for an array not [classes,
                                                   # sensors] or a value not finite
    update_from_chunk(steps, times, readings, channels) -> list[tuple[Alert, ...]]
                                                   # (prompt 107) update_from_readings over a march
                                                   # call's rows at once: steps [rows] integers,
                                                   # times [rows], readings and channels [rows,
                                                   # classes, sensors] (copied, never written); per
                                                   # row the alerts it opened and closed, the state
                                                   # left bit for bit the row-by-row one; at the
                                                   # first row update_from_readings would refuse,
                                                   # the rows before it taken and that refusal
                                                   # raised; TypeError for steps not integer or times
                                                   # not real, ValueError for rows that disagree
    readings -> np.ndarray                         # [classes, sensors], each class's own reading at
                                                   # the last update (a copy); NaN before any
    channel_readings -> np.ndarray                 # [channels, sensors], their channel sums (a copy)
    alerts -> tuple[Alert, ...]                    # every alert so far: closed, then open, each by
                                                   # step_on, class, the sensor's place in the file
    latencies(onsets) -> np.ndarray                # [events, channels, sensors]: the time of the first
                                                   # channel reading at or above threshold at or after each
                                                   # onset minus the onset, an alert open at the onset
                                                   # counting as the onset; inf if none by the last
                                                   # update (step 3, section D's rule; step 2 cut it at
                                                   # the next onset and did not count an open alert).
                                                   # ValueError unless 1-D, finite, non-negative, in
                                                   # order (equal onsets allowed); TypeError for a
                                                   # non-real (checked_onsets, io_manager's)
    state() -> dict[str, ndarray]                  # STATE_NAMES: alert_rows [alerts, ALERT_COLUMNS]
                                                   # (every alert, open ones with NaN step_off and
                                                   # t_off), alert_step, alert_t (NaN before any
                                                   # update), alert_readings (per class; restore sums
                                                   # the channels again)
    restore(state) -> None                         # other names ignored (the tracker's); KeyError for
                                                   # a missing one, saying the checkpoint predates the
                                                   # monitor; ValueError for a shape, a class or sensor
                                                   # not this monitor's, a step not a whole number or a
                                                   # time not finite, a half-open row, a close at or
                                                   # before the open, two open alerts of one sensor and
                                                   # class, a last update not after every row's steps
ALERT_COLUMNS, STATE_NAMES
carries_contamination(event) -> bool               # an initial, a source, a replace one of whose
                                                   # segments states a concentration, or a set that
                                                   # gives its segment one (step 3: the set is a
                                                   # clarification of section D's list)
contaminating_events(scenario) -> tuple[(name, onset), ...]
                                                   # in onset order, then file order; an initial's
                                                   # onset 0, any other's the start of the first
                                                   # interval it is active over (times(), is_active),
                                                   # a step time; ((RUN_START, 0.0),) when none
ArrivalTracker(thresholds, live, onsets, *, channels)
                                                   # [classes], [ny, nx] bool, [events] finite,
                                                   # non-negative, in order, at least one; channels
                                                   # config.channel_classes (checked_channels);
                                                   # TypeError for a non-real, non-bool or non-int
                                                   # member, ValueError otherwise
    onsets -> np.ndarray; first_above -> np.ndarray   # copies; first_above [events, channels, ny,
                                                   # nx], NaN until reached, NaN in SOLID cells
    channels -> tuple[tuple[int, ...], ...]
    update(t, fields) -> None                      # for each event with onset <= t, first_above = t
                                                   # where NaN, non-SOLID and the channel's sum
                                                   # (channel_sums) at or above; t real,
                                                   # finite, above the last; the classes 0 to n - 1
                                                   # on the mesh's shape
    state() -> dict[str, ndarray]                  # ARRIVAL_STATE_NAMES: first_above, arrival_onsets,
                                                   # arrival_t (NaN before any update) and
                                                   # COUNTING_STATE (1.0, prompt 81's mark)
    restore(state) -> None                         # other names ignored; KeyError for a missing map
                                                   # name, saying the checkpoint predates step 3;
                                                   # ValueError for the maps without COUNTING_STATE
                                                   # (the per-class code's checkpoint); ValueError
                                                   # for a shape, other onsets, a non-scalar or inf
                                                   # time, a time in the maps with no update, in a
                                                   # SOLID cell, before its onset or after arrival_t
    record(event_names, t_final) -> ArrivalRecord  # inf where a non-SOLID cell was not reached;
                                                   # one name per event, t_final finite, not before
                                                   # the last update; counting CUMULATIVE
ARRIVAL_STATE_NAMES, COUNTING_STATE ("cumulative_channels"), RUN_START ("run_start"),
CONCENTRATION_KEY ("concentration")
checked_channels(channels, n_classes) -> tuple[tuple[int, ...], ...]
                                                   # one per class, each naming its own class and
                                                   # others of 0 to n - 1 once; TypeError for a
                                                   # non-int (a bool), ValueError otherwise
channel_sums(values, channels) -> dict[int, ndarray]   # channel k: zero, then each named class
                                                   # added in order; new float64 arrays
channel_sum(values, members) -> ndarray            # one channel's
```

As built, `state()` carries every alert, not only the open ones and their peaks as section C
wrote it: the run file's table is replaced whole at each write, so a restart that carried
only the open alerts would write a table without the alerts closed before its checkpoint.
`latencies` is built here, a step ahead of section H's table (which put it at step 3), as
prompt 73 asks; REQ-A04's per-sensor latency in the record and the summary stays step 3's.

Step 3 (prompt 74) changed `latencies` to section D's latency paragraph, the rule the arrival
map keeps: an alert open at an onset counts as the onset, and an event's latency is not cut at
the next event's onset. Step 2 had built section C's contract line ("inf if none before the
next onset or the end"), under which the two instruments disagree at a sensor wherever a
sensor reached for one event is still at or above at the next onset, or first reached after
it; prompt 74 asks that they agree to the step. The agreement is exact because every onset is
a step time: an event starts on an interval boundary and the march puts a step on each.
Section D's list of contaminating events (a replace with a concentration key, a source, the
initial condition) leaves out a set that gives a segment a concentration, the whole-supply
breach of ADR-014 B; `carries_contamination` counts it, recorded as a clarification of section
D in the ADR. A concentration key counts whatever its values.

### placement.py --> tests/test_placement.py, tests/test_time_integration.py, tests/test_sensor_evaluation.py

Built at ADR-015 steps 3 and 4 (prompts 74 and 75): the arrival maps' readers of section D's
"Run files without it", then the scoring, the candidates, the search and the ranking of
section D. Prompt 76b (2026-11-07): the candidates take every scored scenario's
configuration, exclude the source boxes and offer a stand; the all-clear role (section D's
"Two roles"). Imports boundary_registry, config, io_manager, mesh, monitor and staggered (the two
for the candidates' surfaces and openings, step 4). The unit a layout is scored over is
(scenario, event, class), section D's clarification of 2026-11-02: every contaminating event
of every scenario, in every class. Section H's planned `score(latencies, cells, rule, *,
within)` is built without `rule`, since a Score carries every rule; `search` takes the rule.

```
arrival_from_frames(frames: TransportFrames, thresholds, live, onsets, *, channels)
        -> np.ndarray
    # prompt 81: on the channels (channel_sum of each frame, config.channel_classes,
    # checked_channels' refusals), CUMULATIVE maps.
    # [events, channels, ny, nx]: per event, the first stored frame time at or after
    # its onset at or above the channel's threshold; inf where no frame is, NaN in
    # SOLID cells. Never before the march's map and reaching no cell it does not;
    # misses a cell at or above only between two frames. TypeError for a threshold
    # or an onset that is not a real number; ValueError unless one finite,
    # non-negative threshold per class 0 to n - 1 of the frames, live of their
    # shape, onsets 1-D, finite, non-negative and in order (checked_thresholds and
    # checked_onsets, io_manager's, the tracker's and the record's too)
arrival_from_run(run_file: RunFile | path) -> RunArrival
    # the file's /arrival/ (STEP_RESOLVED); else, when it is absent or read_arrival
    # refuses it (KeyError for a missing member, TypeError or ValueError for
    # ArrivalRecord's checks), arrival_from_frames on its frames with the
    # thresholds, mesh and contaminating_events of the configuration the file
    # records and the last frame's time (FRAME_RESOLVED), fallback naming the
    # exception and its message. KeyError with neither maps nor frames;
    # ValueError for a recorded configuration without a scenario section.
    # Prompt 81: the step maps carry /arrival/'s counting (PER_CLASS, the flag,
    # for a group without one); the frames' maps are CUMULATIVE
RunArrival(maps, onsets, resolution, event_names, t_final, counting,
           fallback=None)   # NamedTuple; counting required, no default
STEP_RESOLVED ("step"), FRAME_RESOLVED ("frame")
latency(maps, onsets) -> np.ndarray     # [events, classes, ny, nx], arrival minus the
    # event's onset, inf and NaN kept; ValueError unless 4-D with one map per onset
    # and no arrival before its onset
detection_units(arrivals: Mapping[str, RunArrival]) -> Units
    # one unit per scenario, event and channel, in that order (class, for
    # per-class maps); caps the run's
    # t_final minus the unit's onset. ValueError with no run, maps on two meshes,
    # names not one per event, a resolution that is neither STEP_RESOLVED nor
    # FRAME_RESOLVED, a t_final not finite or before an onset, or (prompt 81)
    # runs of two countings, cumulative beside per-class; TypeError for a
    # scenario name that is not a str or a t_final that is not a real number
Units(latencies [units, ny, nx], caps [units], labels ((scenario, event, class), ...),
      frame_resolved (bool per unit: its run's maps were rebuilt from stored frames),
      counting (the one counting of the units, required; the label's index is
      then the channel, or the class for PER_CLASS))
exclude_units(units, labels) -> Units   # the rest; ValueError for an unknown label
                                        # or none left
score(units, cells, *, within=None) -> Score
    # per unit the least latency over the cells; Score(worst, mean, undetected,
    # coverage, frame_resolved): worst the most over the units (inf when one is
    # undetected), mean over the units of the latency capped at its cap, coverage
    # the fraction at or within `within` (None without it), frame_resolved True when
    # some unit scored is frame-resolved (its latencies upper bounds, prompt 75b). TypeError for cells that are not integer
    # (j, i) or a within that is not a real number; ValueError for no cell, a cell
    # off the grid, twice or SOLID, a within not positive and finite
given_layout(units, cells, *, within=None) -> Layout    # GIVEN, rule None, not exact
candidates(mesh, configs, mount, standoff, *, stand_height=None) -> np.ndarray
    # [n, 2] (j, i), row-major. configs: one SimConfig or a sequence, the scenarios
    # whose units are scored (prompt 76b, review 76 S5); a cell excluded under any of
    # them is out. Non-SOLID cells whose centre lies within `standoff` m
    # (STANDOFF_RTOL, Euclidean) of a named surface's faces to the room: walls (the
    # left and right edges), ceiling, obstacle_tops, obstacle_sides; stand: a cell
    # whose centre's height above the floor is in stand_height (low, high),
    # inclusive, with no SOLID cell below it in its column, the standoff not its
    # rule; free is every non-SOLID cell. A cell with a face on a non-wall segment
    # or vent (an opening), of any configuration or of any interval of its
    # scenario, or within `standoff` of one, is never one, free and stand included
    # (prompt 76); nor is a cell whose centre lies inside a source event's box or
    # within `standoff` of it (prompt 76b). TypeError for a name that is not a str,
    # a configuration that is not a SimConfig, or a standoff or stand height that is
    # not a real number; ValueError for no name, an unknown name or one twice, no
    # configuration, a standoff not positive and finite, a configuration whose own
    # mesh is not the one given (its grid, or its domain and obstacles: the surfaces
    # are the room's, so two rooms would make the answer follow the order, prompt
    # 76d), a stand_height missing with stand or, whenever given, not two values or
    # not finite with 0 <= low < high (checked, and used only with stand, as the
    # loader keeps it: a record made before the stand reloads with the product's
    # band), or no candidate
search(units, candidates, count, rule, *, within=None) -> Layout
    # the units no candidate reaches removed and reported as uncovered; count 1 the
    # argmin and count 2 every pair (exact under either rule); the worst-case rule
    # above two the threshold sweep over a set cover (exact in the worst case, the
    # covers attaining it tie-broken by the mean); the mean rule above two greedy
    # with one-sensor exchanges. Ties under the worst case by the mean (the best
    # the cover enumeration finds, not always the least: ADR-015 D), under the mean
    # by the worst case, then candidate order. The layout's cells are sorted by (j, i). A worst-case search with no
    # layout of the count detecting every coverable unit falls to the mean and
    # returns rule MEAN. TypeError for a count that is not an int; ValueError for
    # an unknown rule, a count not in 1 to the candidates, a candidate SOLID, off
    # the grid or twice, no candidate reaching any unit, or more than
    # MAX_SET_COVER_UNITS (20) units in the set cover
Layout(cells, score, rule, method, exact, units, counting, uncovered,
       distinct_masks, maximal_masks)   # NamedTuple; counting the units' (required);
                                        # the masks the set cover's, at
                                        # its optimum, None for the other methods;
                                        # .frame_resolved is score.frame_resolved
GIVEN, ARGMIN, EXHAUSTIVE, SET_COVER, GREEDY    # the methods
rank(layouts) -> list[Layout]           # by the worst case, then the mean, stable;
                                        # ValueError for none, two unit sets or
                                        # two countings (prompt 81b)
scenario_end(config) -> float | None    # t_e: the latest event end, an initial's its
    # start (0); None without a scenario or when it is not before t_end
clear_times(frames, thresholds, live, areas, end, *, channels) -> (clear, times,
        fractions)
    # prompt 81: on the channels, as arrival_from_frames reads them.
    # clear [channels, ny, nx]: per cell the earliest stored frame time at or after
    # `end` from which every stored frame reads the channel below its threshold; `end` where none
    # from `end` on reads at or above; inf ("not clear") where the last frame does;
    # NaN in SOLID cells. times [n] the frames at or after `end`; fractions
    # [classes, n] the live area's fraction at or above. TypeError for a threshold or
    # end that is not a real number; ValueError for thresholds not one per class,
    # live or areas not the frames' shape, end not finite and non-negative, or no
    # frame at or after it
clear_units(runs: Mapping[str, RunFile | path]) -> ClearUnits
    # one (scenario, channel) unit per channel of each run whose scenario_end is not
    # None, read from its frames on the channels whatever its other records hold. ValueError with no run, no such run, two meshes; TypeError for a name
    # that is not a str
ClearUnits(clear [units, ny, nx], ends [units], times, fractions, spacing [units],
           labels ((scenario, channel), ...), counting)   # NamedTuple; frame-resolved,
                              # spacing the largest frame gap from t_e on; counting
                              # required (CUMULATIVE from clear_units)
clear_score(units: ClearUnits, cells) -> ClearScore
    # ClearScore(layout, room, room_cells, interval, fraction, worst, mean,
    # worst_fraction): per unit the layout's clear time (the latest of its cells'),
    # the room's (the latest over live cells, its cell named), the premature
    # interval room minus layout (NaN where either is not clear), the live area's
    # fraction at or above at the first frame at or after the layout's clear time
    # (NaN where the layout is not clear); worst and mean of the ranking keys (the
    # interval; inf where the room is not clear and the layout is; 0 where the
    # layout is not clear); cell checks as score's
flow_switches(config) -> tuple[float, ...]    # prompt 76c: each interval boundary
    # at which an event active before it has ended and the flow fingerprint
    # (scenarios.flow_fingerprint) differs from the interval's before; () with no
    # scenario; an end at or after t_end is none
after_flow_switch(latencies, onset, switches) -> np.ndarray[bool]
    # latencies' shape: True where onset + latency is finite and strictly after
    # a switch at or after the onset (the arrival read on another flow state).
    # TypeError for an onset or switch that is not a real number or is a bool;
    # ValueError for an onset not finite and non-negative or a switch not finite
room_clear(units) -> (times [units], cells)    # the room's clear time and its cell,
                                               # the first in row-major order
add_all_clear(units: ClearUnits, candidates, cells, count) -> tuple[(j, i), ...]
    # COUNT sensors added to CELLS one at a time: the least worst key, ties by the
    # mean key, then the least worst fraction, then candidate order; sequential, not
    # joint. TypeError for a count that is not an int; ValueError for a count
    # outside 0 to the candidates not in the layout
search_roles(units, clear, candidates, count, all_clear, rule, *, within=None) -> Roles
    # search() at count - all_clear over the detection units, then add_all_clear;
    # Roles(detection, all_clear, layout, clear): layout the whole as a given layout
    # over the detection search's units, clear its ClearScore. TypeError for a count
    # or all_clear that is not an int; ValueError for all_clear outside 0 to
    # count - 1, the two unit sets on two meshes, or of two countings (prompt 81b)
```

### scenarios.py --> time_integration, placement; tests/test_scenarios.py

Built at ADR-014 step 2 (prompt 62), from ADR-014 A, B and G. The contract
replaces the earlier draft's get_active_sources(t) and get_bc_modifications(t):
a boundary modification is an interval's flow state, not a per-call mapping,
and the sources at a time are one rate array per class. Nothing here solves,
marches or writes.

```
ScenarioManager(config, mesh):              # ValueError without a scenario, on another grid's
                                            # mesh, for a source box with no non-SOLID centre,
                                            # or for an interval's vent that boundary_vents.
                                            # vent_runs refuses on the mesh (review 62 S6);
                                            # logs the interval and flow state counts (INFO)
    intervals() -> list[Interval]          # [t_start, t_end), covering [0, t_end); new objects
        Interval: t_start, t_end, fingerprint, mapping, config (SimConfig), events (names)
    flow_states() -> dict[str, dict]       # fingerprint -> the first interval's mapping with it
    n_flow_states -> int                   # the run's flow cost in solves, before any is run
    sources_at(t) -> dict[int, ndarray]    # class -> [ny, nx] rate, summed over active sources;
                                           # rate over the box's non-SOLID cells, an emission
                                           # divided by their area; zero elsewhere
    conditions_for(interval) -> ConcentrationBoundary   # from the interval's configuration
    initial_fields() -> dict[int, ndarray] # the initial event's value per class on non-SOLID
                                           # cells, zero in SOLID cells; zero without one
FLOW_KEYS, TRANSPORT_KEYS                  # the segment keys the fingerprint reads, and not
flow_segments(config) -> list[tuple]       # FLOW_KEYS per segment, contiguous pieces joined
flow_fingerprint(config) -> str            # SHA-256 of flow_segments
```

### time_integration.py --> nothing in src/; scripts/run_scenario.py, scripts/benchmark.py (VAL-022), tests/test_time_integration.py, tests/test_transient_run.py

Tier 1 built at ADR-014 step 4 (prompt 64), from ADR-014 A, C and D with the
amendments of that date; tier 2 at step 6b (prompt 68). Orchestrates and
discretises nothing: the flow is solve_steady's, the step solve_timestep's,
the event model the scenario manager's, the records io_manager's.

```
run(config, run_file=None, *, restart=None, flows_from=None, on_step=None,
    provenance=None, initial=None) -> RunRecord | TransientRunRecord
    # With config.transient: tier 2 (below); flows_from refused, initial refused
    # on a restart. initial under tier 1 refused.
    # ValueError without a scenario or transient section, unless exactly one
    # of run_file (a new run; neither it nor its checkpoint file may exist) and
    # restart (a run file; RunFile.check_restart against config.merged_mapping());
    # flows_from (a new run only): another run file whose flow_inputs equal this
    # run's, its states reused by fingerprint (the message names the first key
    # that differs). Writes /config (the merged mapping and the provenance).
    # Flow states, in interval order, each once: read from the run file (a
    # restart), copied from flows_from, resumed from the checkpoint file's
    # steady checkpoint of that fingerprint (a restart of a capped solve), else
    # solved warm from the state of the interval before it, or from rest for the
    # first; checkpoint_interval hands the steady checkpoint to the checkpoint
    # file; a converged state goes to /flow/<fingerprint>/, a capped one leaves
    # its steady checkpoint and raises FlowNotConvergedError (a diverged one
    # raises it too).
    # The plan: plan_interval per interval, stable_dt the smallest over the
    # classes on the interval's faces. The march: every class one step; at each
    # interval a transport solver on conditions_for(interval) with the budgets
    # carried (restore_budgets), the state's faces and nu_t, and sources_at at
    # the interval's start (None for a class with none). Frames at step 0, every
    # output_interval steps and the last; sensor readings from step 0, every
    # step, appended at each frame and before each checkpoint; the march
    # checkpoint every checkpoint_interval steps and at the last, after that
    # step's frame, with the recovery tracker's state and the start of the
    # plan it stepped. A restart reads the checkpoint before any flow solve,
    # and before the configuration's check refuses one whose budgets carry no
    # leftover (written before ADR-016, naming the unknown leftover); it
    # refuses a t_end at or before its time (naming both), discard_after(its
    # step), and continues bitwise on the plan the checkpoint was written on
    # (its interval's, or the one an earlier restart divided again from
    # plan_start), the interval it lies in divided again from its time when
    # that time is on neither (a later t_end); with no checkpoint,
    # discard_march and march from step 0. A scenario with an initial event
    # is a clean-out: its
    # RecoveryTracker is updated every step, the run stops on hold_time, and
    # /recovery/ is written at the end.
    # With sensors (ADR-015 C, step 2, prompt 73): an AlertMonitor, built after
    # the tracker, reads every sensor at step 0 and after every step, from
    # fields already made read-only (the initial fields included), before the
    # tracker's update; its readings are the stored ones, and the alert table
    # (alert_table) is written whole to /transport/alerts/ with each append of
    # the readings. Its state() joins the tracker's in the checkpoint's carried
    # arrays; a restart restores it and rewrites the table at once. ValueError
    # for sensors without a threshold for every class. Without sensors there
    # is no monitor, no readings and no table.
    # Every run (ADR-015 D, step 3, prompt 74): an ArrivalTracker, built last,
    # on contaminating_events' onsets, updated at step 0 and after every step
    # beside the monitor and before the recovery tracker. Its state joins the
    # checkpoint's carried arrays, so every run now carries them (the
    # clean-out's beside the tracker's); /arrival/ is written at each
    # checkpoint, by a restart from its checkpoint before it continues, and at
    # the end. ValueError for any run without a threshold for every class;
    # KeyError for a restart from a checkpoint without the maps. Prompt 81: the
    # monitor, the tracker and the recovery read the channels; the sensor
    # readings are stored with their channel sums beside them; a restart from
    # a checkpoint whose maps carry no COUNTING_STATE (the per-class code's) is
    # refused with a ValueError before the configuration's check.
smallest_stable_dt(solver, faces, n_classes) -> float   # min over the classes
plan_interval(index, interval, stable_dt, t_start=None) -> IntervalPlan
    # the fewest equal steps no larger than stable_dt (one more when the
    # division rounds over it), at least one
IntervalPlan: index, t_start, t_end, fingerprint, events, steps, dt, stable_dt
    # defined in src/march_records.py (prompt 96b), with MarchStep, the 100:1
    # constants and copies_of; time_integration names them still
    time(i) -> float                # t_start + i dt, t_end exactly at i = steps
MarchStep: step, t, dt, interval, fields (read-only), budgets (copies),
    alerts (the alerts the step opened or closed; () without sensors)
RunRecord: path, intervals, flows, steps, t_final, held, wall_seconds, budgets,
    recovery (RecoveryRecord or None), arrival (ArrivalRecord), restarted_from,
    resumed_plan, alerts (every alert of the run, AlertMonitor.alerts' order; ()),
    latencies (AlertMonitor.latencies on arrival's onsets, [events, channels,
    sensors]; None without sensors), map_latencies (the maps at the sensors'
    cells; equal to latencies to the step)
map_latencies(arrival, cells) -> np.ndarray   # first_above at each cell minus the onset
alert_table(monitor) -> AlertTable  # one row per alert, OPEN_STEP and NaN while open
SENSOR_FACE_RTOL, sensor_cells      # re-exported from monitor (moved at step 2)
FlowSolve: fingerprint, origin (REST, WARM, RESUMED, RUN_FILE, KEPT), outer,
    stop_reason, wall_seconds, warm_from; solved
Provenance(commit, started, machine, concurrent); Provenance.here(commit, concurrent)
FlowNotConvergedError: fingerprint, stop_reason, outer
    # solver_transport's ConservationBreachError passes through run unchanged,
    # the run file and checkpoint file as the last writes left them (ADR-016)
RecoveryTracker(thresholds, initial, cells, live, hold_time, *, channels)
    update(t, fields, means); held() -> bool; state() / restore(state);
    record(names, rate, held) -> RecoveryRecord   # counting CUMULATIVE
    # within spec: every sensor's channel sum below its threshold (prompt 81), and
    # the local field reads the same channels; the local field's
    # "above" is "not below"; the 100:1 times stay per class; the 100:1 level is C0 / HUNDRED_TO_ONE, defined
    # where C0 >= 100 thresholds to DEFINED_RTOL; recovery: the start of the
    # within-spec stretch that reaches the end, if it lasted the hold
sensor_cells(config, mesh) -> tuple[(j, i), ...]   # the cell containing each
    # sensor, the one below or left of it on a face (SENSOR_FACE_RTOL); ValueError
    # for a SOLID cell
air_change_rate(state, mesh) -> float   # domain-edge inflow over the free area
flow_inputs(mapping) -> dict    # less FLOW_FREE_SECTIONS and FLOW_FREE_SOLVER_KEYS
# Tier 2 (step 6b): solve_transient(solver.dt, solver.t_end, transient.scheme,
#   step_tol, step_cap) from initial (rest when None) with the boundary's normal
#   velocities written, stored as the step-0 frame; frames (u, v, p) every
#   output_interval steps and at the last; one StepSeries row per step (the
#   solver's counts and imbalance, and with transient.forces the gauge's drag,
#   lift, C_D and C_L on the step's state), flushed at each frame and before each
#   checkpoint; the transient checkpoint (the step's state and the step before's)
#   every checkpoint_interval steps and at the last. A restart refuses a t_end at
#   or before the checkpoint, discard_after(its step) and resumes
#   (TransientResume), bitwise the uninterrupted march; with no checkpoint,
#   discard_after(0) and march again from the stored step-0 frame. A step at its
#   cap raises TransientStepError after the earlier rows are written. At the end
#   St = forces.strouhal over the stored C_L (D the obstacle's height, U the
#   configured reference velocity) where it reads, C_D its mean over the window
#   from the reading's first crossing, else the last step's.
TransientMarchStep: record (TransientStep), state (FlowState), c_d, c_l (NaN
    without forces)
TransientRunRecord: path, steps, t_final, wall_seconds, outer_mean, outer_max,
    strouhal (StrouhalReading or None), strouhal_refusal, drag_coefficient,
    restarted_from
```

### io_manager.py --> time_integration, scripts/run_scenario.py; tests/test_io_manager.py

ADR-014 D. Step 0 (prompt 60) built the steady checkpoint's group alone, as
two module functions writing into the run file in place; step 3 (prompt 63)
replaced them with RunFile, kept the group's layout, and moved it with the
march's checkpoint into a checkpoint file beside the run file (ADR-014 D's
amendment of 2026-10-17). Every method opens its file, writes or reads, and
closes it; nothing holds a handle between calls. Arrays are stored as "<f8"
and read back bitwise.

```
RunFile(path)
    path: Path                      # the run file, appended at each output
    checkpoint_path: Path           # <run>.checkpoint.h5 (path.with_suffix)
    temporary_path: Path            # <run>.checkpoint.h5.tmp
    write_config(mapping, *, commit: str, started: str, machine: str,
                 concurrent: int, device_stages=None) -> None
        # /config: dataset yaml (config_text(mapping)), attributes sha256 of the
        # text, restart_sha256 (restart_hash(mapping, device_stages)), and the
        # provenance; with device_stages (a cuda run's, prompt 99, ADR-018 J) the
        # attribute device_stages, their names as JSON text ('["march"]' since
        # prompt 102, '["march", "flow"]' since prompt 105); ValueError when /config exists, TypeError/ValueError on bad
        # provenance or stages (checked_device_stages)
    read_config() -> RunConfig      # mapping, sha256, restart_sha256, commit,
                                    # started, machine, concurrent, device_stages
                                    # (None without the attribute); KeyError if absent
    write_device_resumes(resumes) -> None
        # (prompt 107) /config's attribute device_resumes, the JSON text of a
        # sequence of mappings (one per resume after the device's error 719, the
        # scenario runner's record), replaced whole; an empty sequence removes it;
        # KeyError without /config, TypeError for a value JSON cannot hold
    read_device_resumes() -> list[dict]   # the record, [] where there is none
    check_restart(mapping, device_stages=None) -> None
                                    # ValueError "restart refused: <dotted key>
                                    # differs ..." naming the first key, in the
                                    # file's order, changed, added or removed,
                                    # unless only RESTART_EXCLUDED_KEYS differ;
                                    # when the mappings agree and the stages on
                                    # the device do not, naming both lists
                                    # (prompt 99); the file's side is hashed from
                                    # its stored text and stages under the set in
                                    # force now (review 63 S2, prompt 64);
                                    # TypeError for a non-mapping
    write_flow_state(fingerprint, state: FlowState, *, wall_seconds,
                     stage_seconds, rule_readings) -> None
        # /flow/<fingerprint>/: u_faces, v_faces, p (+ k, eps, nu_t); attributes
        # outer, stop_reason (when not None), wall_seconds; child groups
        # stage_seconds and rule_readings holding those mappings as attributes;
        # ValueError for a fingerprint that is not 64 lowercase hex digits or is
        # already in the file (a flow state is solved once and reused)
    flow_fingerprints() -> tuple[str, ...]   # sorted; () without a file
    read_flow_state(fingerprint) -> FlowRecord   # state, wall_seconds,
                                    # stage_seconds, rule_readings; KeyError if absent
    write_frame(step, t, fields: Mapping[int, ndarray], budgets) -> None
        # appends to /transport/: steps int64, times, C_<k> [n, ny, nx] (the
        # FieldHistory keys), budgets [n, classes, len(BUDGET_TERMS)] with the
        # terms as its attribute, initial, current and leftover None stored as
        # NaN; ValueError unless classes are 0..n-1 with one budget each, shapes
        # and classes match the first frame, the file's terms are BUDGET_TERMS
        # (not a file written before ADR-016's column), and step is above the
        # last frame's
    read_frames() -> TransportFrames   # steps, times, fields, budgets per frame;
                                    # the rows read by the file's own terms, a file
                                    # without the leftover column read with the
                                    # leftover None (and read_checkpoint likewise)
    write_sensor_readings(steps, times, readings [n, classes, sensors],
                          names, channels=None) -> None   # appends to
                                    # /transport/sensors/; the names fixed by the
                                    # first write; channels [n, channels, sensors]
                                    # (prompt 81) beside readings, the first write
                                    # deciding whether the file holds them
    read_sensor_readings() -> SensorReadings
    write_sweep_counts(steps, sweeps [n, classes], capped [n, classes]) -> None
        # appends to /transport/sweeps/ (prompt 99, ADR-018 I): steps int64 from
        # step 1 on, sweeps "<i4" (each class's Jacobi sweeps in its implicit
        # solve, 0 to the largest int32), capped bool (the solve stopped at
        # max_diffusion_iter); chunks of SWEEP_CHUNK_ROWS (1,024) steps; written by
        # the march with each chunk of steps where it writes the readings, with
        # or without sensors; the classes fixed by the first write; TypeError for
        # counts or steps not of integers (bools are not) or flags not of bools,
        # ValueError for shapes that disagree, a count out of range, or steps not
        # increasing and above the last
    read_sweep_counts() -> SweepCounts | None   # steps, sweeps, capped; None for
                                    # a file without the group (every file before
                                    # prompt 99): the counts unknown
    write_alerts(table: AlertTable) -> None   # /transport/alerts/, replaced whole
        # (ADR-015 C, step 2): one dataset per ALERT_TABLE_COLUMNS, int64 and
        # "<f8", the sensor names and (prompt 81) the counting as attributes;
        # TypeError for another type
    read_alerts() -> AlertTable     # KeyError without one; PER_CLASS without
                                    # the counting attribute
    discard_after(step) -> None     # drops the frames, readings and (prompt 99)
                                    # sweep counts after step, which a restarted
                                    # march writes again; and
                                    # the tier-2 frames and step rows (step 6b);
                                    # not the alert table, which the restart
                                    # replaces from its checkpoint
    write_transient_frame(step, t, u, v, p) -> None   # /transient/, step 6b
    read_transient_frames() -> TransientFrames   # steps, times, u, v, p
    write_step_series(rows: StepSeries) -> None  # /transient/series/, appended
    read_step_series() -> StepSeries
    write_transient_checkpoint(step, t, state: FlowState, previous: FlowState | None)
        # /transient_checkpoint/ of the checkpoint file, replaced atomically
    read_transient_checkpoint() -> (t, TransientResume)   # bitwise as written
    discard_march() -> None         # drops /transport/ whole and /arrival/: a
                                    # restart with no march checkpoint marches
                                    # again from step 0
    write_recovery(record: RecoveryRecord) -> None   # /recovery/, replacing any:
        # a clean-out's outputs (ADR-014 C), written at the end of the run;
        # datasets thresholds, initial, recovery_time, sensor_time, mean_time,
        # ratio, local_recovery, local_recovery_max ("<f8") and defined (int8);
        # attributes sensor_names, held, t_final, air_change_rate,
        # well_mixed_time, room_recovery_time, the counting (prompt 81; read
        # PER_CLASS when absent) and hold_time when not None.
        # Neither discard touches it (review 63 S3)
    read_recovery() -> RecoveryRecord   # KeyError without one
    write_arrival(record: ArrivalRecord) -> None   # /arrival/, replacing any
        # (ADR-015 D, step 3): datasets thresholds, onsets, first_above ("<f8"),
        # attributes event_names, t_final and (prompt 81) the counting;
        # TypeError for another type
    read_arrival() -> ArrivalRecord     # KeyError without one (a file from
                                    # before step 3); PER_CLASS without the
                                    # counting attribute (before prompt 81)
    checkpoint(step, t, fields, budgets, fingerprint, recovery=None,
               plan_start=None) -> None
        # /checkpoint/ of the checkpoint file: attributes step, t, fingerprint,
        # plan_start when given (the start of the plan the march stepped,
        # prompt 66); C_<k> and budgets as in /transport/; recovery, named
        # arrays the march carries besides (the recovery tracker's, the alert
        # monitor's and the arrival tracker's), in its /recovery/ child
    read_checkpoint() -> MarchCheckpoint   # step, t, fields, budgets,
                                    # fingerprint, recovery ({} without),
                                    # plan_start (None without);
                                    # KeyError without one
    write_steady_checkpoint(checkpoint: SteadyCheckpoint, fingerprint) -> None
        # /steady_checkpoint/ of the checkpoint file: step 0's layout (u, v, p,
        # k, eps, nu_t, the three series; outer, pressure_cap_hits, stop_reason
        # and rule_version when not None) plus attributes fingerprint and
        # eddy_viscosity_sha256 when not None; the writer solve_steady's
        # on_checkpoint is handed, with the fingerprint bound
    read_steady_checkpoint() -> tuple[str, SteadyCheckpoint]
        # ValueError when the group holds some but not all of k, eps and nu_t
    # Every checkpoint write builds the whole checkpoint file under
    # temporary_path (mode "w", so a stale one is truncated, never read), copies
    # the group it does not replace across, closes both files and os.replace's
    # it over checkpoint_path: a kill at any point leaves the previous
    # checkpoint file whole
real_number(name, value) -> float          # TypeError unless a real number (a bool is not)
checked_thresholds(thresholds) -> np.ndarray   # [classes] float64, a new array; TypeError for a
                                # non-real or a bool; ValueError unless 1-D, finite, non-negative
checked_counting(counting) -> str   # TypeError unless a str, ValueError unless in COUNTINGS
CUMULATIVE ("cumulative"), PER_CLASS ("per_class"), COUNTINGS, COUNTING_ATTR ("counting"),
    CHANNELS ("channels")   # prompt 81: how a record compares with the thresholds
checked_onsets(onsets) -> np.ndarray   # [events] float64, a new array; TypeError for a non-real
                                # or a bool; ValueError unless 1-D, finite, non-negative, in order
                                # (equal onsets allowed). The one check of these inputs: the
                                # tracker, ArrivalRecord, AlertMonitor.latencies and placement's
                                # frames reader all take them through it
config_text(mapping) -> str     # yaml.safe_dump, keys in their order, ASCII
restart_hash(mapping, device_stages=None) -> str   # SHA-256 of config_text of
                                # the mapping less RESTART_EXCLUDED_KEYS and
                                # RESTART_EXCLUDED_SECTIONS; with device_stages
                                # (prompt 99) config_text({"device_stages": [...]})
                                # after it, so None hashes as before
checked_device_stages(stages) -> tuple[str, ...] | None   # None, or the names;
                                # TypeError for a str, a non-sequence or a non-str
                                # name, ValueError for an empty name or one twice
SweepCounts: steps [n] int64, sweeps [n, classes] int32, capped [n, classes] bool
SWEEPS ("sweeps"), SWEEP_DTYPE ("<i4"), SWEEP_CHUNK_ROWS (1024),
    DEVICE_STAGES_ATTR ("device_stages")   # prompt 99
RESTART_EXCLUDED_KEYS = (("solver", "max_simple_iter"), ("solver", "t_end"),
                         ("solver", "checkpoint_interval"))
RESTART_EXCLUDED_SECTIONS = ("placement",)   # prompt 75b: the whole section, present
                                # or absent, changed or not; nothing the march
                                # computes reads it, so a file written before it
                                # restarts under the product configuration
BUDGET_TERMS = ("initial", "inflow", "outflow", "source", "deposited_floor",
                "deposited_ceiling", "deposited_wall", "deposited_obstacle",
                "current", "leftover")   # leftover the last column since ADR-016
ArrivalRecord: thresholds [classes], event_names, onsets [events],
    first_above [events, channels, ny, nx] (inf where not reached, NaN in SOLID
    cells), t_final, counting (required, checked_counting)   # TypeError for a non-str name, or a non-real (a bool is not)
                      # threshold, onset or t_final; ValueError for shapes that
                      # disagree, a threshold not finite and non-negative, onsets
                      # not finite, non-negative and in order, or t_final not finite
CONFIG, FLOW, TRANSPORT, SENSORS, ALERTS, CHECKPOINT, STEADY_CHECKPOINT,
    RECOVERY, ARRIVAL, TRANSIENT, SERIES, TRANSIENT_CHECKPOINT   # group names
AlertTable(names, step_on, step_off, size_class, sensor, t_on, t_off,
           reading_on, peak, peak_t, counting)   # size_class the channel; counting required
    # one row per alert, [n] each: int64 ALERT_TABLE_INTEGERS, float64
    # ALERT_TABLE_REALS; step_off OPEN_STEP (-1) and t_off NaN while open;
    # sensor indexes names. TypeError for a name that is not a str; ValueError
    # for an integer column holding a non-whole value, columns of other
    # lengths, a sensor index outside names, or a row open by one of step_off
    # and t_off and not the other
StepSeries(step, outer, pressure_cap_hits, t, worst_imbalance, drag, lift, c_d, c_l)
    # one row per tier-2 step: int64 STEP_SERIES_INTEGERS, float64
    # STEP_SERIES_REALS, NaN forces without transient.forces; 1-D of one length
TransientFrames: steps, times, u, v, p
RecoveryRecord: sensor_names, thresholds, initial, hold_time, held, t_final,
    air_change_rate, well_mixed_time, room_recovery_time, recovery_time, defined,
    sensor_time, mean_time, ratio, local_recovery, local_recovery_max,
    counting   # required; recovery_time and local_recovery per channel
    # times in seconds, NaN where not defined or not reached; the shapes are
    # checked against the classes and sensors when it is built
```

### forces.py --> tests/test_forces.py (time_integration's tier 2 and the VAL-022 harness rows follow in step 6b)

The force on a named obstacle and the Strouhal number of its lift (ADR-014 F,
step 6b). Pressure: each face takes the pressure of the non-SOLID cell beside
it times the face's length. Shear: the u unknowns above and below the body and
the v unknowns beside it, by the momentum predictor's obstacle wall stencil,
``mu phi_P / (half the unknown's cell)`` over the control volume's width, a
corner face a wall over its whole span. Both are first order at the body's
faces, as the predictor's stencils are; on a square body's corners the drag
meets a control-volume momentum balance at about half order
(tests/test_forces.py).

```
ObstacleForces(fx_pressure, fx_viscous, fy_pressure, fy_viscous)  # N/m, frozen
    drag, lift: float           # x- and y-force, N/m, +x downstream, +y up
ForceGauge(mesh: Mesh, config: SimConfig, obstacle: str, reference_velocity: float)
    # ValueError for an unknown name, an obstacle covering no cell, or a
    # reference velocity not finite and positive; TypeError for one not a
    # real number (bool refused)
    height: float               # D, the obstacle's extent in y, m
    forces(u, v, p) -> ObstacleForces   # faces [ny, nx+1], [ny+1, nx]; p [ny, nx]
    coefficients(forces) -> (C_D, C_L)  # over 0.5 rho U^2 D
STROUHAL_PERIODS = 10
strouhal(t, lift, height, velocity) -> StrouhalReading
    # t 1-D, strictly increasing and evenly spaced; lift finite, same shape;
    # the period is the mean spacing of the last eleven upward zero crossings,
    # each linearly interpolated; ValueError for fewer than ten periods or
    # malformed input (height and velocity finite and positive), TypeError for
    # a bool or non-real height or velocity
StrouhalReading(strouhal, period, crossings, spectral_strouhal, resolution, agrees)
    # spectral_strouhal: the rfft peak over the same window less its mean;
    # agrees: within one resolution D / (U T) of the zero-crossing reading
```

### Retired modules

The collocated SIMPLE solver `src/solver_ns.py` (ADR-008) and its ghost-cell
boundary layer `src/boundary.py`, with `tests/test_solver_ns.py` and
`tests/test_boundary.py`, were retired on 2026-10-02 (PR 29) once ECR-001 had
closed with them as its before-and-after baseline. They are not carried as
plumbing: a reader who needs them checks out the annotated tag
`collocated-final`, placed on 98f8b1f, the last commit that holds them. What
they measured is in ECR-001, ADR-008, ADR-010 (planned against built),
`docs/reports/inlet_flux_comparison.md` and
`docs/reports/pressure_solver_probe.md`, and their 22 `collocated-jacobi` rows
stay in `benchmarks/results.jsonl`, which `scripts/benchmark.py --summary`
still prints; `run_case` refuses the label by name. `IterationState`, which
both solvers handed their callback, is defined in `src/stopping.py`.

---

## 5. Scope Boundaries

### In Scope (v1)

- 2D vertical cross-section domain
- Incompressible Navier-Stokes (SIMPLE algorithm), laminar or with the k-epsilon turbulence model (ADR-012)
- Finite Volume on structured rectangular grid
- Staircase representation of internal obstacles
- Five-class Eulerian particle transport with settling and diffusion
- Cunningham slip correction for sub-micron particles
- Four contamination scenarios: door seal leak, HEPA filter breach, equipment dust release, and the clean-out (recovery), added 2026-10-16 (Alex's decision 3 of that date, ADR-014; recorded under the scope change process with PROJECT_PLAN's Phase 4 rows)
- Alert monitoring with configurable sensors and ISO 14644 thresholds
- Sensor placement comparison across scenarios
- Animated visualizations, one size channel in the air and the sizes compared by deposition (REQ-V02)
- Hybrid Python/C++ (and CUDA) implementation (NumPy reference solver for validation, a compiled core for production; ADR-017)
- Centralized YAML configuration
- Phase-gated development with validation tests before code

### Out of Scope (v1)

- 3D simulation (the core is written per direction, ADR-017 decision 4; the 3D model is Phase 8, opened by an ECR after Phase 7)
- LES, DNS, and RANS models other than k-epsilon
- Thermal buoyancy / hot equipment convection
- Ionizer / electrostatic precipitation (extension point preserved per ADR-007)
- Unstructured meshes
- Multi-room or multi-bay simulation
- Real-time sensor hardware integration
- GPU acceleration beyond the single-GPU CUDA port of the core (e.g., multi-GPU, tensor core exploitation; ADR-017)
- Particle-particle interactions, coagulation, electrostatic effects
- Thermophoresis

### Scope Change Process

Any change to scope boundaries during development must be:
1. Documented in the PR description with rationale
2. Reflected in this document
3. Reflected in docs/PROJECT_PLAN.md
4. Reviewed for cascade impact using the dependency map above

---

## 6. Architecture Decision Records

ADR-008 and ADR-010 to ADR-019 are files in `docs/ADR/`; the others are in the development plan document. Summary reference:

| ADR | Decision | Key Rationale |
|-----|----------|---------------|
| ADR-001 | Finite Volume discretization | Industry standard (Fluent, OpenFOAM). Conservation built into the method. |
| ADR-002 | 2D vertical cross-section | Captures gravity, HVAC flow, stratification. 3D adds complexity without proportional insight. |
| ADR-003 | Structured grid with staggered layout, non-uniform spacing, staircase boundaries | Clean room geometry is rectangular. Staggered arrangement gives natural pressure-velocity coupling. Non-uniform spacing enables efficient near-wall resolution. |
| ADR-004 | Laminar flow assumption (Superseded by ADR-012) | Clean-room 'laminar flow' means unidirectional supply; at Re 89,500 the room's flow is turbulent (ECR-002). |
| ADR-005 | Hybrid Python/CUDA C++ | Python orchestration with pure NumPy reference solver for validation, CUDA C++ kernels via pybind11 for accelerated production runs. NumPy solver is the primary implementation through Phase 3 validation. CUDA acceleration is a separate deliverable after solver physics are validated. *Superseded in its implementation by ADR-017 (accepted 2026-11-16): the whole step in a C++ core through nanobind, then CUDA; the NumPy reference stays.* |
| ADR-006 | Five particle size classes | Spans diffusion-dominated to settling-dominated regimes. Maps to ISO 14644. |
| ADR-007 | Ionizer modeling deferred | Scope risk. Extension point (v_ext) preserved in transport solver interface. |
| ADR-008 | Collocated ghost cell wall treatment (Superseded by ADR-010) | O(h) wall accuracy accepted for simplicity. Industry-standard approach. VAL-001 relaxed from 1% to 2.5%. |
| ADR-010 | Solver Architecture V2: Staggered Grid, Non-Uniform Mesh, QUICK Advection | Staggered MAC grid removes the collocated ghost-cell wall leak; the closed-domain sum of the mass imbalance is exact to rounding, and the stopping rule holds the per-cell imbalance and the signed domain sum below 1e-10 at every validation stop (ECR-001 acceptance criterion 6, as ADR-010's planned-against-built table records it). On the open channel condition (d) was met at a zero crossing of a decaying oscillation of the net outflow, not where it had settled, which Alex accepted on 2026-10-01; the oscillation was the weighted Jacobi correction's, and under conjugate gradients (d) holds from the first outer iteration (ECR-003 step 2, `docs/reports/ecr003_step2_baseline.md`, section 6). The VAL-002 v error once cited here was measured against a corrupted Ghia table (ECR-001 erratum). Non-uniform mesh clusters cells toward the walls; on the VAL-001 stencil it costs accuracy at a fixed cell count. QUICK by deferred correction; weighted Jacobi (superseded by ADR-013); the error_estimate stopping rule. Records what ECR-001 built, with planned against built. |
| ADR-011 | Transport Solver Architecture: Face-Advected Cell-Centred Concentration (Accepted at merge, PR 30) | Concentration at cell centres, advected by the staggered face velocities the NS solver exposes (REQ-S13), so a uniform haze drifts only at the rate the stopping rule bounds (REQ-T11, VAL-012). QUICK's face value bounded by the UMIST limiter under forward Euler at Courant number at most 1/2, non-negative and bounded (REQ-T12, VAL-013); implicit diffusion and deposition. Settling as a face increment between fluid cells only, every solid-facing or domain horizontal face taking the deposition velocity whole (VAL-014). One mass budget, sources included, for every conservation claim. VAL-004 in two rows with measured thresholds. Clean supply by default, no recirculation. Ten decisions of 2026-10-03 listed at its top; Accepted (built) with planned against built since the Phase 3 gate (2026-10-15, prompt 58). |
| ADR-012 | Turbulence Model: k-epsilon on the Staggered Solver (Accepted 2026-10-04, with ECR-002; Accepted (built) 2026-10-15, ECR-002 closed, with planned against built) | The product room runs at Re 89,500 on its height and the laminar solver does not converge on it (`docs/reports/product_case_reynolds.md`). k-epsilon, both variants built, RNG for the product and standard for the published comparisons; scalable wall functions on walls and obstacle faces; k and eps by the transport scheme in pseudo-time, positive by construction; the eddy viscosity in the momentum conductances by Patankar's face rule, with the stress terms constant viscosity let drop as an explicit source; a fifth stopping condition on the eddy viscosity; particle diffusivity Brownian plus nu_t / Sc_t. The outlets gain a condition for entering air and the hood a fixed-flow exhaust segment (REQ-S18). The pressure solve moves to ECR-003. Nine decisions of 2026-10-04 listed at its top, the ninth a probe of convergence before the build (ECR-002 step 0); gains planned against built when ECR-002 closes. |
| ADR-013 | Pressure Correction Solver: Jacobi-Preconditioned Conjugate Gradients (Accepted 2026-10-06, with ECR-003; built, with planned against built, ECR-003 closed 2026-10-07) | Weighted Jacobi needs 28,000 to 378,000 sweeps per correction on the product mesh to reach a relative residual of 1e-3 to 3e-3, and a steady product solve would take 10 to 42 hours; Jacobi-preconditioned CG reaches 1e-8 in about 860 iterations, 0.16 s, keeps the per-cell update the GPU path wants with three reductions per iteration, needs no new dependency and converges on the closed cavity with b projected onto the range (`docs/reports/pressure_solver_ecr003.md`). The stop is the relative residual `pressure_rtol`, default 1e-8, with a rounding floor and the iteration cap reported. Supersedes ADR-010's weighted sweep. Its named successor, multigrid preconditioning of the same loop, built 2026-10-14 as an option, the default unchanged (prompt 53, `docs/reports/pressure_multigrid.md`). |
| ADR-014 | Scenarios and Time Integration: Piecewise-Steady Flow, Time-Accurate Transport, and a Transient Solve for the Cylinder (Proposed 2026-10-16, prompt 59, before the Phase 4 build; Accepted 2026-10-16 by Alex, with the equipment vents of its section J as an amendment; Accepted (built) 2026-10-28 at the Phase 4 gate, with planned against built) | Two tiers (Alex, 2026-10-16): the room's flow is a sequence of steady states, one per distinct set of velocity boundaries, each solved once per run and warm-started, with the particles marched through time on it; the square cylinder (VAL-022, proposed) runs a true transient, an implicit step with SIMPLE outer iterations inside it. Short events as their steady extreme; a fourth reference scenario, the clean-out. The transport march, not the flow, sets a scenario's cost, and a warm start saves little of a re-solve because the stop is set by the slow mode's geometric decay (`docs/reports/probe59/tables59.md`). Twelve decisions put to Alex at its top: the re-solve trigger and cache, the scenarios' Courant number, BDF2 with SIMPLE per step and a velocity-step criterion, the door as a two-way exchange, the scenario schema with `base:` inheritance (REQ-C03), within spec as every sensor below threshold with the ISO 14644-3 100:1 time reported, one HDF5 run file with checkpoint and restart, VAL-008 on a smooth monotone front with the Courant number halved per refinement, the cylinder's clustered grid and OPEN thresholds, the plan's three modules with the solver changes in the modules that own the arithmetic. Built in section G's eight steps, prompts 60 to 69 (2026-10-16 to 2026-10-28); step 7's scenario runs and the gate report are `docs/reports/phase4_scenarios_report.md`, and the departures per step are the ADR's dated notes and its planned-against-built table. |
| ADR-015 | Alert Monitoring and Sensor Placement: Spreading Checked Both Ways, a Read-Only Monitor, Arrival Maps (Proposed 2026-10-29, prompt 70, before the Phase 5 build; Accepted 2026-10-30 by Alex, prompt 71, with the counter's sample time OPEN; built 2026-11-05, prompt 76, with planned against built) | Three decisions of Alex's (2026-10-29): a design pass first; the Phase 4 gate's spreading condition checked both ways, a validation row of a line source in decaying grid turbulence (VAL-024, proposed; a plane jet in the first version, replaced on review 70 by Alex's decision of 2026-10-29) and a sensitivity sweep of the scenarios to the supply's turbulence intensity and dissipation length and to the Schmidt number, before any detection result; placement by arrival maps, the first time each cell is at or above its threshold, kept during the march as the recovery field is. Eight decisions put to Alex at its top: the line-source case and its boundaries (a uniform inflow carrying the source station's k and eps, walls far from the plume, a fixed-flow outlet, no pressure outlet) and its threshold (Alex's, 2026-10-30: the width within 20% at 20 and 50 M, 80 M reported and carried as a limit), the sweep's inputs, ranges, grid and readings, the monitor's contract and sensor model (the containing cell, read every step, never written), the arrival map's storage, the scoring rules and the search (exact for the worst-case rule, NumPy only), the latency report's configurations, the Phase 4 conditions' order, REQ-A01, A03 and A05 reworded to testable forms, and six build steps with the coverage debt paid first. The probes (`docs/reports/probe70/`): the solver's k decays with the model's own exponent and its line-source plume, run at Warhaft's 2.5 cm, is 1.7 and 1.3 times the measured width at 5 and 10 M, 1.03 at 20 M, 0.853 at 50 M and 0.784 at 80 M (Warhaft 1984's data, digitised in prompt 70c, which lie on the Anand and Pope curve within 5% from 30 to 80 M; 0.77 of the curve at 100 M, where the data end), the same on both grids; the breach on 160x60 leaves every sensor 5.7 cells or more outside the plume's threshold contour across the supply-turbulence range (15.6 on 320x120 at the file's inputs, the only arm read there), with the plume's width changing by 14% at most, and the arrival maps show the sensors stand outside the plume. REQ-T14 proposed for the width clause. |
| ADR-016 | The Conservation Budget of the Implicit Transport Solve (Proposed 2026-11-12, prompt 78; Alex's decision of 2026-11-12) | The implicit solve's leftover, dt times its final residual summed, is booked as its own budget term; each step's solve stops only when its leftover is within leftover_share * conservation_limit * S * dt / t_end, so the accumulated leftover is at most leftover_share * conservation_limit * S(t) t / t_end on any grid and run length; a run whose accumulated leftover reaches conservation_limit * S is refused. |
| ADR-017 | The Phase 6 Architecture: the Whole Step in a C++ Core, then CUDA, then 3D (Proposed 2026-11-15, prompt 85; six decisions of Alex's of 2026-11-15; Accepted 2026-11-16 by Alex, the 3D model moved to its own phase, Phase 8) | The run profile (prompt 84) bounds a port of the plan's two kernels at 2.3 to 2.8 times on a run, so the flow solve's outer iteration and the march's step move whole into a C++ core with the fields resident, on Linux under WSL2, written per direction with 2D only built, double precision on the CPU; CUDA follows on the same 2D problem, single precision only where measured to pay; the 3D model as Phase 8, opened by an ECR after Phase 7. Parity at two levels: building blocks to 1e-12 or bitwise, a whole run within the noise band the probe measured (`docs/reports/phase6_design.md`). |
| ADR-018 | The CUDA Port of the Core, Phase 6 Step 7 (Proposed 2026-11-28, prompt 98; Accepted 2026-11-29 by Alex, six answers) | The device's elementwise arithmetic under `--fmad=false`, IEEE division and square root, no flush of subnormals and no fast math, and its fixed-order reductions, are the CPU core's bit for bit; CUDA's log, pow and exp are not the C library's. Every stage is ported bit for bit the CPU core's first, with the fixed-order dot products, and the faster variants are measured against the band afterwards as options; the elementary functions' device form comes from Arm's optimized-routines and the CPU core keeps the system C library; `solver.backend: cuda` runs the stages ported so far and the rest runs on the CPU core, the run file recording which; the run file records the per-step sweep counts from both backends; a stage stays in single precision when its band reading passes and the run is at least a quarter faster; WSL2 is the platform of record for the device. |
| ADR-019 | The System Model in SysML v2 (Proposed by the strategy chat and Accepted by Alex 2026-12-11, on his answers to its section H; the pilot slice, the transport march, built in prompt 111) | The system's structure, interfaces, requirements and their verification are written as SysML v2 text, validated locally and offline by the OMG Pilot kernel in WSL and checked against the code and the test records in CI: structure against the source's import graph, traceability, verification read from pytest's JUnit XML and never typed into the model, and the website's drawings against the elements they show. The model replaces this document slice by slice, each slice with a ledger (`docs/model_migration/`) that gives every paragraph and row a destination; a slice's text leaves this document once Alex accepts the slice, and the document is archived when the last one lands. |

---

## Document History

| Date | Change | Author |
|------|--------|--------|
| 2026-04-14 | Initial version. Architecture defined pre-development. | Alex Moroz-Smietana |
| 2026-04-15 | Phase 2 architecture updates: collocated grid with Rhie-Chow (REQ-S07), Jacobi pressure solver (REQ-S08), hybrid advection scheme (REQ-S09), configurable under-relaxation (REQ-S10). ADR-005 amended from C/ctypes to CUDA C++/pybind11 with NumPy reference solver. REQ-S06 and REQ-N03 updated accordingly. | Alex Moroz-Smietana |
| 2026-04-16 | ECR-001 approved: solver architecture rebuild. REQ-S07 and REQ-S09 replaced for staggered grid and QUICK advection. REQ-S11 and REQ-S12 added for non-uniform mesh and direct BC imposition. ADR-003 amended, ADR-008 superseded, ADR-010 added. | Alex Moroz-Smietana |
| 2026-09-19 | Section 3.1 dependency graph replaced by a generated dependency matrix; 3.4 components, 3.5 runtime edges and 3.6 source fingerprint added as generated regions (scripts/gen_system_map.py). Section 2 untouched. | Alex Moroz-Smietana |
| 2026-09-19 | REQ-S02 rationale corrected: the measured VAL-001 error on 80x40 is 2.04%, identical on CI and locally, which is why the criterion is 2.5% rather than 2%. The 1.54% previously recorded in PROJECT_PLAN.md was not reproducible at the commit that claimed it. Requirement value unchanged; the ECR-001 tightening to < 1% after the rebuild is unaffected. | Alex Moroz-Smietana |
| 2026-09-19 | solve_steady gains an optional on_iteration callback plus last_pressure_sweeps and stage_seconds attributes for the benchmark harness (scripts/benchmark.py). Observability only; solver logic unchanged. | Alex Moroz-Smietana |
| 2026-09-20 | ECR-001 steps 1 and 2: mesh contract extended with per-cell widths, center-to-center face distances and per-axis stretching (REQ-S11); staggered.py added with the MAC layout and face-to-center averaging (REQ-S07); SimConfig gains stretch_x and stretch_y from an optional mesh section. Solver logic unchanged. | Alex Moroz-Smietana |
| 2026-09-21 | ECR-001 step 3: boundary_registry.py extracted from boundary.py as the configuration interpretation both boundary layers share (REQ-S12.1, derived from REQ-S12); boundary_staggered.py added with exact normal-component imposition and the tangential and pressure conditions exposed as data (REQ-S12). Collocated interface and output unchanged. Cascade rules and contracts added for the three boundary modules. | Alex Moroz-Smietana |
| 2026-09-22 | ECR-001 step 4: momentum.py added, the staggered momentum predictor with QUICK advection by deferred correction over an upwind implicit matrix (REQ-S07, REQ-S09). Its MomentumPrediction return is the coefficient contract for the step 5 pressure correction. Not integrated into solve_steady; collocated solver and harness rows unchanged. | Alex Moroz-Smietana |
| 2026-09-22 | ECR-001 step 5: pressure.py added, the staggered pressure correction (REQ-S04, REQ-S08 as written). The closed-domain right-hand side sums to zero to rounding, measured directly (acceptance criterion 6). Undamped Jacobi found not to converge on the closed system (exact -1 eigenvalue); recorded in docs/reports/pressure_correction_step5.md, REQ-S08 not amended. Not integrated into solve_steady; collocated solver and harness rows unchanged. | Alex Moroz-Smietana |
| 2026-09-22 | REQ-S08 clarified, not amended: weighted Jacobi with w = 2/3 satisfies it, since each cell still reads only previous-iteration neighbors. Rationale recorded in the requirement: the plain update has an exact -1 eigenvalue on the closed-domain system, which the weight maps to -1/3. pressure.py gains the JACOBI_WEIGHT constant and a public sweep(); correct() uses the weighted sweep, and the closed-cavity correction now converges. Not integrated into solve_steady; collocated solver and harness rows unchanged. | Alex Moroz-Smietana |
| 2026-09-22 | ECR-001 step 6: solver_staggered.py added, the staggered SIMPLE loop over momentum.py and pressure.py, alongside the collocated solver, which is unchanged. Contract added; cascade rows and section 4 headings for the staggered modules now name solver_staggered as their consumer; the collocated retirement moves to a later step. Stopping rule identical in definition to the collocated one, on the staggered layer's exact inlet flux. Measurements in docs/reports/staggered_integration_step6.md. | Alex Moroz-Smietana |
| 2026-09-22 | REQ-S07 rationale and the ADR-010 summary no longer claim a VAL-002 v defect: that error was measured against a corrupted Ghia v table, replaced by Table II as reference ghia_1982_re100_r2 (ECR-001 erratum). Requirement text unchanged. | Alex Moroz-Smietana |
| 2026-09-23 | The review Action (.github/workflows/review.yml) removed; the opening paragraph now names the local review and test commands that check branches against this document. No requirement, contract or module changed. | Alex Moroz-Smietana |
| 2026-09-24 | stopping.py added, the error_estimate stopping rule: the estimated iteration error over the largest prescribed boundary velocity, the worst per-cell mass imbalance, and the summed imbalance over the through-flow, each below its tolerance, with no pass at the iteration cap. REQ-S01 and REQ-S04 clarified, not amended: under error_estimate REQ-S01's tolerance applies to the estimated iteration error, and REQ-S04's per-cell tolerance is enforced at stopping together with the summed bound on the flux drift. SimConfig gains three optional solver keys (stopping_rule, default velocity_step; iteration_error_tol; mass_imbalance_tol) and rejects any unknown solver key. StaggeredSolver gains converged and stop_reason and is bitwise unchanged under the default rule; NavierStokesSolver refuses error_estimate. Contract, cascade rows and the system map updated. See docs/reports/stopping_rule_evidence.md, section 9. | Alex Moroz-Smietana |
| 2026-09-25 | StaggeredSolver exposes flux_scale, read-only: the flux scale its error_estimate rule was built with, None under velocity_step, so scripts can record the value the rule ran on. No behaviour change. The stopping.py component row names all three conditions. | Alex Moroz-Smietana |
| 2026-09-25 | Cascade row for solver_staggered.py lists scripts/val001_order.py (review 25 S1) and scripts/self_convergence.py (ECR-001 step 8 report, F8), the scripts that read the solver's public shape, and says the harness stores velocity_step_below_tol as residual_below_tol. No requirement, contract or module changed. | Alex Moroz-Smietana |
| 2026-09-30 | REQ-S04 clarified again, not amended: error_estimate gains condition (d), the absolute signed domain sum of the per-cell imbalance below mass_imbalance_tol, ECR-001 criterion 6's domain-sum clause, which nothing checked before (review 27 B1). No configuration key. The imbalance callable returns an ImbalanceSummary (worst, absolute_sum, signed_sum) in place of a pair; stopping.py gains RULE_VERSION, which scripts/stopping_probe.py and scripts/val001_order.py (through its new reuse_key) store with saved solves. Contract and the stopping.py cascade row updated. Cavity stops bitwise unchanged; channel stops later. See docs/reports/stopping_rule_evidence.md, section 10. | Alex Moroz-Smietana |
| 2026-09-30 | ECR-001 step 9. REQ-S02 amended to < 1% on 80x40 (ECR-001 section 6) and REQ-S03 to score against marchi_2009_re100 with ghia_1982_re100_r2 reported unscored (amendment of 2026-09-24), each with its measured value. REQ-S11 amended to the per-axis, mirrored stretching step 1 built; REQ-S04's Verified By corrected (VAL-007 is Phase 3's). REQ-S01, S07, S08, S09 and S12 checked against the build and unchanged. Section 2.1 names the staggered solver as the NS solver; the collocated solver and boundary.py are described as the kept harness baseline, no longer as retired in a later step, and the NavierStokesSolver contract no longer claims staggered storage. ADR-010 added as a file and its summary row updated; ADR-008's row corrected to 2.5%. No module, interface or generated region changed. | Alex Moroz-Smietana |
| 2026-10-01 | The harness records RULE_VERSION in the params of every error_estimate row and keys its summary on it; an error_estimate row without it reads as version 2, the three-condition rule (review 28 B1). The stopping.py cascade row names scripts/benchmark.py. The three rows taken at 8aac137, never on main, were replaced by rows that carry the version. Condition (d) accepted as built: it is met at a zero crossing of the net outflow's decaying oscillation (docs/reports/stopping_rule_evidence.md, section 10). No requirement, contract or rule behaviour changed. | Alex Moroz-Smietana |
| 2026-10-01 | The ADR-010 summary row states continuity as ADR-010's planned-against-built table does (review 27 S2); REQ-S03's floor against Ghia placed where its source puts it, u near y = 0.85 on the vertical centerline and v at the jet stations (S3); REQ-S02's measured value is the row taken under stopping rule version 3. No requirement value changed. | Alex Moroz-Smietana |
| 2026-10-01 | Section 3.2 rows for config.py, mesh.py, solver_ns.py, solver_staggered.py and csolver/ and the section 4 headings for mesh.py, solver_ns.py and solver_staggered.py brought in line with the generated import graph and with section 2.1 (review 27 B2): existing importers listed from the graph, planned consumers marked, the transport and time-integration consumers of the NS solver routed to solver_staggered, csolver/ to the solver of record. A constants.py row added. The solver_staggered contract says it lacks compute_residual and solve_timestep. No requirement, module or generated region changed. | Alex Moroz-Smietana |
| 2026-10-02 | The collocated solver retired (PR 29, Alex's decision of 2026-10-02): src/solver_ns.py, src/boundary.py and their tests deleted; annotated tag collocated-final on 98f8b1f, the last commit holding them; IterationState moved to stopping.py with its fields unchanged. Section 2.1 names the staggered solver as the only solver; REQ-S02's rationale keeps the collocated measurement as history, and REQ-S12.1's names the staggered layer and the Phase 3 concentration layer as the registry's readers. Section 3.2 rows and section 4 contracts for the two modules removed; the solver_staggered row and contract state the public shape in its own terms; a Retired modules note added to section 4. The harness and the viewer default to staggered-jacobi, and the 22 stored collocated rows still summarize. The adaptive outer iteration is deferred to a later efficiency pass, not Phase 3. No staggered computation changed: val002_20x20 reproduces bitwise. REQ-S02 and REQ-S03 move from the deleted solver_ns.py annotation to solver_staggered.py's, which changes the generated traceability table; REQ-S08 stays with pressure.py alone, which does that work. The scenarios.py cascade row and section 4 heading name the boundary layers (planned, Phase 4) in place of the deleted boundary module. | Alex Moroz-Smietana |
| 2026-10-03 | ADR-011, the Phase 3 transport design, added as a file with status Proposed (PR 30). REQ-S13 (the NS solver exposes its face velocities) and REQ-T11 (a uniform field stays uniform to the bound the stopping rule's per-cell condition sets) added as proposed, each with rationale and verification; no existing requirement's text changed. The solver_transport.py contract stub replaced by ADR-011's draft, marked planned, and a boundary_concentration.py contract added, marked planned; the staggered.py and solver_staggered.py contracts gain FaceVelocities and face_velocities, marked planned. Cascade rows for both planned modules; the particles.py row names its second consumer and the sign conventions. No module or generated region changed. | Alex Moroz-Smietana |
| 2026-10-03 | ADR-011 revised to Accepted at merge on Alex's decisions of 2026-10-03 (PR 30, builder-fix pass after premise review 30 and test 30). REQ-T12 (positivity and boundedness) added. REQ-T11 reworded: REQ-S04's clauses named rather than lettered, every inlet carries the uniform value, the bound in its per-cell form, the product-configuration clause moved to a deliverable (decision 6); REQ-S13 names the clauses likewise. REQ-T06's rationale gains a note on v_ext as a drift velocity; its text is unchanged. The solver_transport.py draft contract gains the sources argument and the FieldHistory writer and counts over non-SOLID cells; boundary_concentration.py's drops settling_u; the SimConfig and BoundarySpec contracts carry the planned transport keys; the config.py and staggered.py cascade rows name the planned readers. Verified By names VAL-012, VAL-013 and VAL-014. No existing requirement's text changed; no module or generated region changed. | Alex Moroz-Smietana |
| 2026-10-03 | The first Phase 3 build (PR 31): staggered.py gains FaceVelocities, check_staggered_pair and edge_cells, and StaggeredSolver sets face_velocities at the end of every solve (REQ-S13 built; its Verified By names the tests). SimConfig gains the optional transport section as a TransportSpec and BoundarySpec the three segment keys, each allowed on one segment type; the product supply is hepa_filtered. boundary_registry.py gains segment_at and coverage_along, the one derivation of which faces a segment covers with SOLID cells read as walls, and boundary_staggered.py reads its cell and corner conditions from it with its public contract unchanged. boundary_concentration.py built to its contract, which moves from planned to built with the surface codes; cascade rows for config, staggered, boundary_registry, boundary_concentration, particles and solver_staggered updated. No requirement's text changed. | Alex Moroz-Smietana |
| 2026-10-03 | PR 31's fix pass on review 31 and test 31 (Alex's decisions 1 to 3 of 2026-10-03): a boundary segment with an unknown key, two overlapping segments on one edge, and a concentration key on a zero-normal velocity_inlet fail the load, and NaN or infinity is rejected wherever a number is expected; REQ-C02's rationale names them. A zero-normal velocity_inlet is a wall to the scalar layer (ADR-011 E amended). staggered.edge_cell_inputs derives the coordinates and SOLID mask both boundary layers hand coverage_along, and get_inlet_flux attributes flux by the name coverage gives each face. BoundarySpec.concentration is a tuple and the three keys are keyword-only; FaceVelocities owns its data and, with ConcentrationFaces, has eq=False; SURFACE_NAMES removed. Contracts for config.py, staggered.py, boundary_registry.py, boundary_staggered.py and boundary_concentration.py updated; cascade rows for staggered.py and boundary_registry.py. No requirement's text changed. | Alex Moroz-Smietana |
| 2026-10-03 | The transport solver built (PR 32, branch phase3/transport-solver): src/solver_transport.py to ADR-011 B, C, D and F, its contract from planned to built with the built signatures (limited_face_values, stable_dt infinite at rest, sources validated, last_diffusion_sweeps and diffusion_converged, MassBudget.current, FieldHistory.every and the npz keys). Cascade rows for config, mesh, staggered, boundary_concentration, solver_staggered, particles and solver_transport name the built consumer and the seven test files; the section 4 headings likewise. REQ-T01, T03 to T08, T11, T12 and N01 Verified By name the test files. VAL-003, VAL-004 (two rows), VAL-007, VAL-012, VAL-013 and VAL-014 measured (docs/PROJECT_PLAN.md). validation/metrics.py and validation/transport_cases.py are the tests' shared instrument. No requirement's text changed. | Alex Moroz-Smietana |
| 2026-10-03 | PR 32's fix pass on review 32 and test 32 (Alex's decisions 1 to 3 of 2026-10-03): ADR-011 H amended twice, VAL-014's doubled-floor control dropped with the floor-face control named as the composition's guard, and VAL-003's gate step moved to a diffusion number of 0.1 by the measured error split. The transport solver's contract gains the ParticleProperties and ScalarConditions protocols, finiteness and dtype checks on every input before any arithmetic, a bool dt refused, IndexError named, diffusion_tol stated as relative, and relative() ValueError before the first step (review B2). The momentum.py cascade row and heading name solver_transport and the quick_face_values conventions it depends on. Five behaviours of the solver that no test could fail on (review B1) each gain a test that its removal fails. No requirement's text changed. | Alex Moroz-Smietana |
| 2026-10-04 | ECR-002 accepted by Alex on 2026-10-04; its section 5 requirement and scope text entered here in step 0's pull request. REQ-S01 clarified, not amended (condition (e) on the eddy viscosity and rule version 4 with the turbulence model on); REQ-S10 amended (`alpha_turbulence`) and REQ-T01 amended (the diffusivity Brownian plus the turbulent term of REQ-T13); REQ-S14 to S18 and REQ-T13 added. None of the new or changed clauses is built yet, and each row names the ECR-002 step that builds it. Section 5: in scope, incompressible Navier-Stokes laminar or with the k-epsilon model; out of scope, ADR-004's exclusion of turbulence modelling removed and LES, DNS and other RANS models added. Section 6: ADR-004 superseded by ADR-012, an ADR-012 row added, and the list of ADRs held as files corrected. The register pin in tests/test_system_map.py widened to REQ-S18 and REQ-T13. No module, contract or generated region changed. | Alex Moroz-Smietana |
| 2026-10-05 | ECR-002 step 1, first commit (prompt 35): src/scalar_scheme.py holds the face value, the advective flux and the implicit solve, moved out of solver_transport.py with per-face conductances, a cell sink and a per-cell step; the transport gate tests return bitwise main's fields at every step (results/builder35/). Its contract and cascade row added; limited_face_values leaves the solver_transport contract; momentum.py's quick_face_values is read by scalar_scheme, not solver_transport. A departure from ADR-012 I, which named import from the transport solver: a flow-side model importing the particle solver would invert the layers. No requirement's text changed. | Alex Moroz-Smietana |
| 2026-10-05 | ECR-002 step 1, second commit (prompt 35): SimConfig gains the optional turbulence section as a TurbulenceSpec (model, variant defaulting to standard, wall_treatment, cfl_number in (0, 1/2], alpha_turbulence in (0, 1], max_iter, tol), validated per REQ-C02 with unknown keys refused; absent means the model is off. The config.py contract and cascade row name it; REQ-S10's rationale notes alpha_turbulence is validated now and read from step 6. No solver reads the section yet. No requirement's text changed. | Alex Moroz-Smietana |
| 2026-10-05 | ECR-002 step 1, records (prompt 35): src/turbulence.py built, k and eps on a prescribed face field, both variants; its contract added with the departures from ADR-012 I's draft (the shared scheme module, a conditions object passed every step, the edges' tangential velocities in it, ADR-012 F's harmonic face rule, eps held exactly; wall_viscosity not built), its cascade row, and scalar_scheme's held mask. REQ-S14's rationale says what is built; REQ-S15's rationale and Verified By name the step's assertion and the tests; VAL-015 passes for both variants. No requirement's text changed. | Alex Moroz-Smietana |
| 2026-10-05 | ECR-002 step 1, fix pass on review 35 and test 35 (prompt 35b): KEpsilonModel.step checks the state's nu_t (non-negative, finite) and that k, eps and nu_t are zero in SOLID cells before any arithmetic, and the strain's face differences read a face beside a SOLID cell as zero; the turbulence.py contract says so. Line 4 and REQ-S16's rationale and Verified By record step 1 built and the transport solver's fields hashed against main. The config.py, mesh.py and staggered.py cascade rows and the mesh.py and staggered.py headings name scalar_scheme and turbulence where they import them. No requirement's text changed. | Alex Moroz-Smietana |
| 2026-10-06 | ECR-003 accepted by Alex on 2026-10-06 with ADR-013's six decisions; its section 5 text entered here in step 1's first commit (prompt 37). REQ-S08 amended: the pressure correction is solved by Jacobi-preconditioned conjugate gradients from p' = 0 to a relative residual `pressure_rtol` or a rounding floor of 1e-13 times the flux scale, confirmed on the true residual at exit, or to a reported iteration cap, with b projected onto the range on a closed domain; the Jacobi text and its 2026-09-22 clarification are history. REQ-S04 clarified again, not amended: the per-cell imbalance is the residual of the p' equation, so `pressure_rtol` bounds it relative to u*'s. Section 6 gains ADR-013 and marks ADR-010's weighted sweep superseded. Not built in this commit; the contracts, cascade rows and generated regions follow in the same pull request. | Alex Moroz-Smietana |
| 2026-10-06 | ECR-003 step 1 built (prompt 37, branch feature/ecr003-pressure-cg): src/pressure.py solves the correction by Jacobi-preconditioned conjugate gradients (apply_operator, conjugate_gradient, ConjugateGradientResult, PRESSURE_SOLVER_VERSION, RESIDUAL_FLOOR, ZERO_SCALE; PressureCorrection carries iterations and reached_cap; the corrector forms flux_scale and refuses a closed domain in two components); SimConfig reads pressure_rtol in [1e-10, 1), refuses pressure_tol by name and exposes SOLVER_KEYS, the one solver-key list the harness records from (issue 38); StaggeredSolver renames last_pressure_sweeps to last_pressure_iterations, counts pressure_cap_hits and does not stop under velocity_step on a capped correction; IterationState.pressure_sweeps becomes pressure_iterations. The harness label is staggered-cg, staggered-jacobi retired beside collocated-jacobi; saved solves carry PRESSURE_SOLVER_VERSION or the label. Contracts for config.py, pressure.py, solver_staggered.py and stopping.py and their cascade rows updated; the pressure.py contract records the departures from ADR-013 D's draft. REQ-S08's Verified By tests exist; VAL-001 and VAL-002 are retaken in step 2. Every laminar field changes beyond rounding. | Alex Moroz-Smietana |
| 2026-10-06 | ECR-003 step 1 fix pass (prompt 37b) on review 37 and test 37. pressure.py: STAGGERED_METHODS and STAGGERED_METHOD, the method label looked up by PRESSURE_SOLVER_VERSION, which scripts/benchmark.py, scripts/view_field.py and scripts/self_convergence.py import; the constructor refuses an open domain with a component of the cells with an equation that holds no outlet cell, as it refuses a closed domain in two components; conjugate_gradient checks its arguments; ConjugateGradientResult and PressureCorrection carry products, every product with the operator, and IterationState gains pressure_products as its last field, which the harness counts its work in (row schema 2, work.inner_products). scripts/stopping_probe.py reads every truth through solve_truth; scripts/val001_order.py's reuse key carries PRESSURE_SOLVER_VERSION. Contracts and the pressure.py and stopping.py cascade rows updated; tests/test_turbulence.py named among mass_imbalance's consumers. No committed configuration or validation case is refused; criteria 3 and 4 unchanged. | Alex Moroz-Smietana |
| 2026-10-07 | Note to the 2026-10-01 entry that begins 'The harness records RULE_VERSION', on condition (d) (ECR-003 step 2): the decaying net-outflow oscillation at whose zero crossing (d) was met belonged to the weighted Jacobi correction, which left a median 99.9% of u*'s imbalance in the corrected faces on the two VAL-001 80x40 channels. Under ECR-003's conjugate gradients the faces balance to rounding at every outer iteration, and on those channels conditions (b) to (d) hold from the first and (a) alone sets the stop (`docs/reports/ecr003_step2_baseline.md`, section 6). The entry above stands as history; no requirement, contract or rule behaviour changed. | Alex Moroz-Smietana |
| 2026-10-07 | ECR-003 steps 2 and 3 (prompt 38); the request closed. REQ-S02's and REQ-S03's rationales name the values of the `staggered-cg` rows at 311034e (4.108e-4 and 3.024e-3; u 1.057e-3 and v 7.356e-4 of the lid speed) and say that the orders of convergence were measured under the weighted Jacobi correction and are not retaken, with the largest change the measured field differences can cause beside each (0.003 on 1.99, 6e-4 on the cavity's); the requirement texts are unchanged. A dated note beside the 2026-10-01 entry on condition (d): the net-outflow oscillation was the Jacobi correction's. Section 6's ADR-013 row: built, with planned against built. Line 4 records the closure. No module, contract, cascade row or generated region changed. | Alex Moroz-Smietana |
| 2026-10-07 | The cleanup pull request (prompt 39, branch fix/deferred-findings-cleanup), which closes GitHub issues 33, 36, 40, 42, 45, 47, 51 and 63. src/pressure.py: PRESSURE_BLAS_THREADS = 1, applied by conjugate_gradient around the CG loop with threadpoolctl (user_api blas, one ThreadpoolController built at import); threadpoolctl>=3.2 is added to requirements.txt; ECR-003 criterion 4 is met under the default environment and the face hash of val001_80x40 is unchanged, so PRESSURE_SOLVER_VERSION stays 2 (docs/reports/blas_threads.md). The unreachable-region refusal's message no longer says every correction would reach the cap. src/mesh.py: OBSTACLE_EDGE_TOLERANCE (1e-9 of the local cell width) on all four obstacle edges, which moves 50 cells of clean_room_default (column 57, the server rack's x_end edge) and no cell of any validation configuration. src/particles.py: TypeError for a bool or np.bool_ size_class. src/boundary_staggered.py: TangentialCondition has eq=False. src/solver_transport.py: a 0-d bool array is refused as dt. validation/metrics.py: lid_velocity and inlet_velocity are public and poiseuille_reference holds the analytic profile. validation/cases.py: load_wall_clustered validates before it divides. The contracts of mesh.py, particles.py, pressure.py and solver_transport.py are updated. No requirement changed. | Alex Moroz-Smietana |
| 2026-10-07 | ECR-002 step 2 built (prompt 40, branch feature/ecr002-transport-coupling): solve_timestep gains the keyword-only `eddy_viscosity` (REQ-T13, ADR-012 F). The diffusivity of an interior face between two non-SOLID cells is the Brownian coefficient plus nu_t / Sc_t, the face value of nu_t the distance-weighted harmonic mean of the two cell values (zero when either is), formed once per call and passed to the implicit solve as per-face conductances; every other face, the advection, settling, deposition, sources, budget and stable_dt are unchanged, and None is the laminar path with every field the 43 step-taking tests of the seven transport files return hashed equal to origin/main's at 4ece52f (20,662 steps; results/builder40/). `transport.turbulent_schmidt` is a new optional key (TransportSpec.turbulent_schmidt, None when absent, no default in code); the default configuration carries 0.7. The field is refused before any arithmetic when it is not a float64 ndarray, has the wrong shape, is not finite or is negative in a non-SOLID cell, or when Sc_t is not configured; values in SOLID cells are not read. REQ-T01 and REQ-T13 move from planned to built with their tests named. The new gate rows beside VAL-007, VAL-012 and VAL-013 run a prescribed non-uniform field (validation.transport_cases.prescribed_eddy_viscosity); VAL-012's at the committed implicit tolerance never iterates, so it also runs at 1e-15, where the departure falls from 4.0e-12 to 1.9e-12: the smoothing prompt 40's revised prediction (c) allows (its erratum). No requirement text changed. | Alex Moroz-Smietana |
| 2026-10-08 | ECR-002 step 3 built (prompt 42, branch feature/ecr002-fixed-flow-outlets): the boundary type `fixed_flow_outlet`. config.py accepts it with an optional positive `velocity`, refuses the inlet's component and concentration keys on it, and checks the two decision 4 rules that need no mesh at load; boundary_registry.py gains FIXED_FLOW_OUTLET and fixed_flow_condition; boundary_staggered.py resolves each segment's outward velocity once, from the shared coverage and the mesh's face widths, exposes it as fixed_flow_velocities(), writes it as a Dirichlet normal velocity with zero tangential velocity, leaves the segment out of the inlet flux, the pressure outlets and get_max_boundary_velocity, and refuses a remainder that is not positive; boundary_concentration.py needs no code (a fixed-flow outlet is an outflow face with no deposition), and turbulence.py a note for step 6. The product configuration moves its four returns (no velocity) and the hood (0.5 m/s) to the new type, so it has no pressure outlet and the corrector takes its closed-domain path. REQ-S18 and the other records follow in the same pull request. | Alex Moroz-Smietana |
| 2026-10-08 | ECR-002 step 4 built (prompt 43, branch feature/ecr002-viscosity-field): momentum with a cell viscosity field. The momentum.py contract gains predict's mu_eff (ADR-012 D's face rule, form b's stress source) and wall_mu (the wall-function hook, its corner layout and read faces), the sweep count and the obstacle wall stencil, diffusion and QUICK, with its corner rule; it says which pressure the solver returns and that no outlet datum is built (Alex, 2026-10-08). The solver_staggered.py contract gains solve_steady's eddy_viscosity keyword; the config.py contract the optional solver key momentum_sweeps (SOLVER_KEYS thirteen); the config.py and momentum.py cascade rows say who reads what. REQ-S14's rationale and Verified By name the coupling built and its tests; REQ-S16's record step 4's hashes. The momentum.py annotation's responsibility updated and both momentum.py and solver_staggered.py declare REQ-S14. No requirement's text changed. | Alex Moroz-Smietana |
| 2026-10-08 | ECR-002 step 3, fixes from review 42 and test 42 (prompt 42b). config.py refuses, at load, a fixed_flow_outlet in a file with no velocity_inlet, a `velocity` on a pressure_outlet and a blank `velocity` on a fixed_flow_outlet (Alex's decisions of 2026-10-08); `get_max_boundary_velocity` behaves as before and its docstring and contract line say what it measures (the largest velocity the room is driven by). REQ-S18's verification column no longer cites the gitignored results directory. REQ-S18 gains the velocity-inlet rule (review 42b S2). | Alex Moroz-Smietana |
| 2026-10-09 | ECR-002 step 6 built (prompt 45, branch feature/ecr002-coupled-solve), the coupled solve. config.py: velocity inlets that admit air state turbulence_intensity and dissipation_length with the turbulence section, refused otherwise; the section is refused under velocity_step. boundary_staggered.py: wall_faces. turbulence.py: the wall functions (KAPPA, E_WALL, Y_STAR_FLOOR, wall_viscosity, inflow_values, TurbulenceBoundary). momentum.py: stencil_viscosity. solver_staggered.py: the coupled outer iteration, turbulence_state, rule_version and rule_version(config), eddy_viscosity refused with the section. stopping.py: condition (e), the version the rule's, RULE_VERSION retired. Contracts, cascade rows and REQ-S01, S14, S15 and S17 updated; turbulence.py now imports boundary_registry and boundary_staggered. VAL-016 split by Alex (2026-10-09): the implementation against the same-grid 1D solve, the model's core k against the refined one (tests/test_turbulent_channel.py). VAL-001, its stretched twin, VAL-002 and the 40x15 ladder bitwise the base at every code commit. | Claude (builder), Alex Moroz-Smietana |
| 2026-10-10 | ECR-002 step 6, k and eps advected by upwind (prompt 48, branch feature/ecr002-turbulence-advection; Alex's decision of 2026-10-10, ADR-012 C and I). config.py: the turbulence block gains the optional `advection_scheme`, `upwind` or `umist`, absent meaning upwind, validated as `variant` is; the transport block's key and its umist default are unchanged. turbulence.py: step 1 takes the configured face value. The config.py and turbulence.py contracts, the config.py cascade row and REQ-S15's Verified By (the positivity tests under both schemes) say so. VAL-001, its stretched twin and VAL-002 hash to the base; no requirement's text changed. | Alex Moroz-Smietana |
| 2026-10-11 | ECR-002 step 7, condition (e)'s scale (prompt 50, branch feature/ecr002-rule-e-scale; Alex's decision of 2026-10-11, ADR-012 E amended). stopping.py: `viscosity_scale`, the molecular nu plus the median nu_t of the FLUID cells; `ErrorEstimateRule` takes `viscosity_condition` at construction in place of `nu_scale`, and `update` takes `nu_scale` with each step; `viscosity_scale_history`; RULE_VERSION_WITH_E is 5. solver_staggered.py forms the scale from each outer iteration's relaxed nu_t and passes it; `rule_version` reports 5 with the turbulence section. REQ-S01 clarified again, not amended. No other module changes; `TurbulenceBoundary.largest_inlet_eddy_viscosity` is no longer called by the solver. |
| 2026-10-12 | ECR-002 step 7, k and eps by conjugate gradients (prompt 51, branch feature/turbulence-cg-solve; Alex's fallback decision of 2026-10-12, ADR-012 C's note of that date). scalar_scheme.py: implicit_step takes `method`, JACOBI (the default) or CONJUGATE_GRADIENT, with the same max-norm stop and the cap counted in the method's iterations; a CG solve that reaches its cap or ends with a value at or below zero in a solved cell falls back to Jacobi from C*; ImplicitResult gains method, iterations (was sweeps), fallbacks and fallback_sweeps; the CG loop runs in its own one-thread BLAS limit. turbulence.py: both solves name CONJUGATE_GRADIENT; last_sweeps becomes last_iterations, with last_fallbacks. solver_transport.py names JACOBI. The scalar_scheme.py and turbulence.py contracts, the config.py contract's max_iter, the scalar_scheme.py cascade row and its component annotation updated. VAL-001, its stretched twin and VAL-002 hash to main, and a 240-system Jacobi battery is bitwise main's (REQ-S16). No requirement's text changed. See docs/reports/turbulence_cg_solve.md. | Alex Moroz-Smietana |
| 2026-10-14 | ADR-013's named successor built as an option (prompt 53, branch feature/pressure-multigrid; Alex's decision of 2026-10-14, ADR-013 decisions 1 and 2 noted). src/multigrid.py, new: additive-correction multigrid by 2x2 aggregation, its coarse operators the exact Galerkin sums, one symmetric V(1,1) cycle with weighted Jacobi smoothing and a dense pseudo-inverse on the coarsest level. src/pressure.py: conjugate_gradient takes its preconditioner as a callable (jacobi_preconditioner, multigrid_preconditioner), the diagonal one the same product as before; PressureCorrector reads pressure_preconditioner and, on a closed domain under multigrid, removes the preconditioned vector's mean. src/config.py: the optional solver key pressure_preconditioner, jacobi or multigrid, absent meaning jacobi, in SOLVER_KEYS, so the harness records it in every row. The default is unchanged: VAL-001, its stretched twin and VAL-002 reproduce the base's stop, count and face hash. REQ-S08 noted, not amended; the default is Alex's decision on the report's measurements. The contracts of config.py and pressure.py are updated, multigrid.py's added, with its cascade row. | Alex Moroz-Smietana |
| 2026-10-14 | Multigrid becomes the default pressure preconditioner (prompt 54, branch feature/multigrid-default; Alex's decision of 2026-10-14, ADR-013 decision 1). src/multigrid.py: every level's smoother weight is the fixed SMOOTHER_FACTOR / 2 (2/3), the power iterations, POWER_ITERATIONS and Level.eigenvalue removed, because every level is weakly diagonally dominant and lambda_max(D^-1 A) is at most 2 by Gershgorin; Multigrid raises ValueError for a finest system that is not weakly diagonally dominant. src/config.py: pressure_preconditioner absent means multigrid (DEFAULT_PRESSURE_PRECONDITIONER); jacobi stays selectable and is bitwise the pre-prompt-53 loop. src/pressure.py: PRESSURE_SOLVER_VERSION 3 with the label staggered-mgcg, because the default changes every iterate and so every saved history; scripts that store the version solve again. validation/cases.py: with_pressure_preconditioner. scripts/benchmark.py: the method label selects the preconditioner (staggered-mgcg multigrid, staggered-cg the diagonal, stored rows keep staggered-cg), METHODS and CELL_UPDATE_DEFINITIONS follow. REQ-S08's text names the multigrid preconditioner and the diagonal on request. Every laminar face hash changes and is retaken in the same change (docs/reports/multigrid_default.md). | Alex Moroz-Smietana |
| 2026-10-14 | The hashes of record under the multigrid default (prompt 54, commit E): REQ-S16 holds the diagonal's laminar face hashes beside the default's, with the date and commit; docs/reports/multigrid_default.md has the table. No interface changed. | Alex Moroz-Smietana |
| 2026-10-15 | ECR-002 step 8 (prompt 56, branch feature/ecr002-step8-product). No module changed. configs/clean_room_default.yaml is the product configuration (320x120, the k-epsilon section, error_estimate, the step 8 solver keys; Alex's decision 3 of 2026-10-15); configs/clean_room_l1_return3_closed.yaml and clean_room_l2_left_supply.yaml are the two layouts; validation/cases.py and scripts/benchmark.py gain the `product` family and the preset `val018_320x120`, whose row is in benchmarks/results.jsonl. Section 1's stakeholder need carries the closed variant clause. REQ-S01 and REQ-S14 name the VAL-018 row. docs/reports/ecr002_step8_product.md. | Claude (builder) |
| 2026-10-15 | Alex's decisions before the Phase 3 gate (prompt 58, branch phase3/gate-report). Section 1: the comparative claim stated per metric, and VAL-021 closed as a documented gap (the transport's turbulent spreading unvalidated against measurement). No module, interface or requirement text changed; `configs/clean_room_default.yaml` and the two layout files carry `max_simple_iter` 15,000 (ECR-002 step 8's note). | Alex Moroz-Smietana |
| 2026-10-15 | ECR-002 closed at step 9 (prompt 58, branch phase3/gate-report). The status line states the build; ADR-012's row reads Accepted (built) with planned against built. No module, interface, requirement text or generated region changed. | Alex Moroz-Smietana |
| 2026-10-15 | ADR-011's planned-against-built table added at the Phase 3 gate (prompt 58); its row reads Accepted (built). No module, interface, requirement text or generated region changed. | Alex Moroz-Smietana |
| 2026-10-16 | ADR-014, the Phase 4 design, proposed (prompt 59, branch phase4/design): two tiers of time integration, short events as their steady extreme and the clean-out scenario recorded as Alex's decisions of 2026-10-16; twelve decisions put to Alex with probes under `docs/reports/probe59/` (the warm-started re-solve of the product room against rest, the cylinder's implicit step at six settings and a long march, the transport scheme's observed order for VAL-008, the room's scales and the transport march's cost). Section 6 gains the row. The planned contracts of section 4 (scenarios.py, monitor.py) are unchanged until built; ADR-014 G carries the draft contracts for scenarios.py, time_integration.py, io_manager.py and the solver changes (a warm start and a transient loop in solver_staggered.py, a transient term in momentum.py, interior clustering in mesh.py, the scenario schema in config.py). Section 5 gains the clean-out as the fourth scenario (prompt 59b, under the scope change process). No module, generated region or requirement text changed. | Claude (builder) |
| 2026-10-16 | ADR-014 accepted by Alex (prompt 60, commit 0): the recommendation of each of its twelve decisions as written, decision 11's thresholds left OPEN as its recommendation states, and one amendment, the equipment vents as airflow only (ADR-014 J, step 0b; the limit in H). Section 4 gains ADR-014 G's contracts, marked planned: the scenario section of SimConfig and the obstacle-face segment, the transient argument of predict, FlowState, the warm start, flow_state and solve_transient on StaggeredSolver, and the scenarios.py contract replaced (intervals, flow_states, sources_at, conditions_for, initial_fields); headings for time_integration.py and io_manager.py. Section 3.2's scenarios.py and time_integration.py rows rewritten to the planned contracts and an io_manager.py row added. Section 6's ADR-014 row reads Accepted. No module, requirement text or generated region changed. | Claude (builder) |
| 2026-10-16 | ADR-014 step 0 built (prompt 60, branch phase4/step0-warm-start). solver_staggered.py: `FlowState`, `SteadyCheckpoint`, `CAP_STOP`; `solve_steady` gains the keyword-only `initial` (the warm start of ADR-014 A, the start prompt 59's probe made by patching, bitwise) and `resume` (the continuation of ADR-014 D, bitwise the uninterrupted solve); `flow_state` and `steady_checkpoint` set by every solve. stopping.py: `ErrorEstimateRule.window` and `restore`. New module io_manager.py: the run file's `/steady_checkpoint/` group, written and read back bitwise (the rest of the file is step 3's). turbulence.py: `TurbulenceBoundary.largest_inlet_eddy_viscosity` removed (no caller in src/ since 2026-10-11; ADR-014 I). Section 4's solver_staggered, stopping, turbulence and io_manager contracts and section 3.2's rows for them updated; the generated regions regenerated with io_manager. Every hash of record (REQ-S16's three and the rest of `docs/reports/multigrid_default.md`'s table, ECR-002 step 8's L0, prompt 59's T1 rest arm) reproduces with neither keyword (`docs/reports/adr014_step0.md`, section 3). No requirement text changed. | Claude (builder) |
| 2026-10-16 | ADR-014 step 0b built (prompt 61, branch phase4/step0b-vents): the equipment vents. config.py: `location: obstacle` with `obstacle`, `face` and `recirculate_from` on BoundarySpec, every load refusal of ADR-014 J, and a file of stated outlets that balance the inflow accepted (the closed box). mesh.py: `Mesh.obstacle_mask`, the one placement rule. staggered.py: `ROOM_EDGE_OF_FACE`, `ObstacleFace`, `obstacle_face_inputs`. boundary_registry.py: `vents`, `coverage_on`, `covers_face`, `OBSTACLE`; it now imports staggered. boundary_staggered.py: `VentRun`, `VentFaces`, `vent_runs`, `vent_face_masks`, `vent_runs()`, `vent_faces()`, `MESH_BALANCE_TOLERANCE`; the vents in apply_normal_velocity, the inflow sums, the remainder rule and the velocity scale. momentum.py keeps a vent face's value; pressure.py unchanged but its notes. scalar_scheme.advective_flux gains `vents=None`. turbulence.py drops the vent span from the wall functions and reads the vent faces. boundary_concentration.py: `Recirculation`, ConcentrationFaces' `vent_u`, `vent_v` and `recirculation`; it now imports boundary_staggered. solver_transport.py advects through and books the vents and fills a recirculating discharge each step. Every configuration without vents bitwise unchanged (`docs/reports/adr014_step0b.md`). No requirement's text changed. | Claude (builder) |
| 2026-10-16 | Prompt 61b, review 61's fix pass on phase4/step0b-vents. config.py: `MESH_BALANCE_TOLERANCE` moves here from boundary_staggered.py, beside `BALANCE_TOLERANCE`; a `recirculate_from` pair whose flows differ is refused at load, and `boundary_staggered.vent_runs` refuses one whose flows differ on the covered faces. `VentRun`'s arrays are read-only; `BoundaryRegistry.vents` documents its return. REQ-S16's row gains step 0b's transport check. No requirement's text changed. | Claude (builder) |
| 2026-10-17 | ADR-014 steps 1 and 2 built (prompt 62, branch phase4/step1-scenarios). config.py: the `scenario` section (ScenarioSpec, EventSpec, Replace, Set, Source, Initial, merge_mappings, class_thresholds; from_dict gains base_dir), every rule of ADR-014 B at load and every interval's merged mapping validated through from_dict; an empty replacement removes a segment (ADR-014 B, amendment of 2026-10-17). scenarios.py built: ScenarioManager with section G's contract, FLOW_KEYS and TRANSPORT_KEYS (ADR-014 A, amendment of the same date), flow_fingerprint. boundary_vents.py: VentRun, VentFaces, vent_runs and vent_face_masks moved from boundary_staggered.py, unchanged; ROOM_EDGE_OF_FACE moved from staggered.py to boundary_registry.py, which drops the registry's import of staggered; boundary_concentration no longer imports boundary_staggered. Section 3.2 gains the boundary_vents.py row and the scenarios.py row as built; section 4's config.py and scenarios.py contracts are built, boundary_vents.py's added. REQ-C03's verification names its tests; config.py's annotation serves it. Four reference scenario files under configs/. Every hash of record unchanged. | Claude (builder) |
| 2026-10-17 | Prompt 62b, the fix pass of review and test 62 on phase4/step1-scenarios. config.py: `EVENT_TIME_RTOL` (1e-9 of t_end), one instant for the overlap check, `times()`, the new `ScenarioSpec.is_active` and the end-by-t_end check (review 62 S5); `ScenarioSpec.path`, the scenario file (S4). scenarios.py: the manager runs `boundary_vents.vent_runs` on every interval (S6), so it imports boundary_vents; `sources_at` reads `is_active`. The join rule and the fan rule ratified (ADR-014 A and B, S8). Section 3.2's config.py row names boundary_vents and staggered (S2); three references to `boundary_staggered.vent_runs` now name `boundary_vents.vent_runs` (S1). | Claude (builder) |
| 2026-10-17 | ADR-014 step 3 built (prompt 63, branch phase4/step3-run-file). io_manager.py: `RunFile` replaces step 0's two functions: the run file, opened, appended and closed at each output (/config with the merged mapping's YAML text, its SHA-256 and the restart hash; /flow/<fingerprint>/; /transport/ frames under FieldHistory's keys, the budgets per class per frame and the sensor readings), and the checkpoint file `<run>.checkpoint.h5` with /checkpoint/ (the march) and /steady_checkpoint/ (step 0's layout plus the fingerprint and the eddy viscosity digest), each write building the file whole under a temporary name and swapping it in with os.replace; `check_restart` refuses a changed key other than RESTART_EXCLUDED_KEYS (the cap, t_end, the checkpoint cadence), naming it; `discard_after` drops the frames after a restart's checkpoint. config.py: the optional `solver.checkpoint_interval` (SOLVER_KEYS gains it last). solver_staggered.py: `solve_steady(on_checkpoint=...)` and `SteadyCheckpoint.eddy_viscosity_sha256`, a resume under another prescribed field refused. solver_transport.py: `TransportSolver.restore_budgets`. Section 4's config, solver_staggered, solver_transport and io_manager contracts and section 3.2's rows updated; the generated regions regenerated (io_manager now imports solver_transport). ADR-014 D amended with the orchestrator's three decisions of 2026-10-17. No requirement text changed. | Claude (builder) |
| 2026-10-17 | ADR-014 step 4 built (prompt 64, branch phase4/step4-time-integration). time_integration.py (tier 1): run, plan_interval, IntervalPlan, MarchStep, RunRecord, FlowSolve, Provenance, FlowNotConvergedError, RecoveryTracker, sensor_cells, air_change_rate, flow_inputs; the section 4 contract replaces the planned one, and run gains run_file, flows_from and provenance beside ADR-014 G's restart and on_step. config.py: scenario.hold_time (ScenarioSpec.hold_time) and SimConfig.merged_mapping(). io_manager.py: check_restart hashes the stored text under the excluded keys in force now, so the 3.2 row's sentence about widening the set is true for existing files (review 63 S2); /recovery/ (RecoveryRecord, write_recovery, read_recovery), discard_march, and checkpoint(..., recovery=) with MarchCheckpoint.recovery. Section 3.1 gains the time_integration row (generated); 3.2's rows for config, solver_staggered, solver_transport, scenarios, io_manager and time_integration name the built consumer; the config contract's stale step 3 line (review 63 S6) corrected. No requirement text changed. | Claude (builder) |
| 2026-10-17 | ADR-014 step 5 built (prompt 65, branch phase4/step5-val008, PR 92): `tests/test_grid_convergence.py`, VAL-008's criterion row (the limited front on 0.02 and 0.01 m), the upwind control, the Gaussian pulse and the front on a stretched mesh reported; ADR-014 E as built and the plan's VAL-008 row amended. REQ-N02's text stands and its verification is VAL-008. No module, interface or generated region changed. | Claude (builder) |
| 2026-10-17 | Prompt 66, step 4's follow-ups (review 64, test 64, branch phase4/step4-followups). io_manager.py: `checkpoint(..., plan_start=None)` and `MarchCheckpoint.plan_start`, the start of the plan the march stepped, so a second restart of an extended run continues on the plan the extension divided again (S4.1); section 4's contract updated. time_integration.py: a restart reads its checkpoint before any flow solve and refuses a t_end at or before its time, naming both (S4.2); `resume_point` reads `plan_start`. config.py: a scenario on a turbulent configuration without `transport.turbulent_schmidt` (S3), and a `hold_time` whose initial event starts every class below its threshold (S5), are refused at load. `scripts/run_scenario.py` prints a class nothing supplied as not defined (S2). `configs/scenario_clean_out.yaml` runs to 240 s with no hold (S1, ADR-014 C). `tests/helpers.py` holds the helpers more than one test file uses. No requirement text changed; every hash of record unchanged. | Claude (builder) |
| 2026-10-17 | ADR-014 step 6a built (prompt 67, branch phase4/step6a-transient). momentum.py: `predict(..., transient=None)`, implicit Euler or BDF2 at the unknown faces (IMPLICIT_EULER_WEIGHTS, BDF2_WEIGHTS), None bitwise the steady path. solver_staggered.py: `solve_transient(dt, t_end, *, initial, step_tol, step_cap, on_step=None, scheme="bdf2")`, `TransientStep`, `TransientStepError`, `transient_steps`, TRANSIENT_STOP; the per-step criterion scaled by the largest prescribed boundary velocity, not reference_velocity. Section 4's planned lines for both become built; the momentum and solver_staggered cascade rows gain the step; the generated regions regenerate. No requirement text changed; every hash of record unchanged. | Claude (builder) |
| 2026-10-18 | Prompt 67b (review 67, test 67): solve_transient sets last_mass_imbalance from the failing step's faces when a march fails, and its contract says so; StaggeredSolver's and FlowState's summaries and stop_reason name the march. Section 2.6: REQ-N02's Verified By gains VAL-023, the order in time, noted as the nearest requirement; no requirement text changed. | Claude (builder) |
| 2026-10-28 | Prompt 68c (review 68 S2): forces.strouhal refuses a bool or non-real height or velocity (TypeError) and a non-finite one (ValueError), as ForceGauge does for its reference velocity; section 4's contract says so. No other module changed. | Claude (builder) |
| 2026-10-18 | ADR-014 step 6b built (prompt 68, branch phase4/step6b-cylinder). config.py: Breakpoint, StretchSpec.breakpoints and faces, breakpoint_faces, MAX_GROWTH_RATIO; the transient section (TransientSpec, ForceSpec, TRANSIENT_SCHEMES, STEP_COUNT_ROUNDING, BDF2 and IMPLICIT_EULER moved here from solver_staggered). mesh.py takes a breakpoint axis's faces. New module forces.py (ForceGauge, ObstacleForces, strouhal, StrouhalReading). solver_staggered.py: solve_transient(resume=TransientResume), TransientStep.pressure_products. io_manager.py: /transient/, the StepSeries and /transient_checkpoint/. time_integration.py: tier 2 (TransientMarchStep, TransientRunRecord, run(..., initial=)). Section 2.6 gains REQ-N04 (the orchestrator, 2026-10-18), verified by VAL-023, replacing the trace under REQ-N02. Section 4's contracts, the cascade rows and the generated regions follow. Every hash of record unchanged. | Claude (builder) |
| 2026-10-28 | Phase 4 gate (prompt 69, branch phase4/step7-gate): ADR-014's row reads Accepted (built) with planned against built; the four reference scenarios run on the product grid and reported in `docs/reports/phase4_scenarios_report.md`, with the proposed verdict for Alex. No module, contract or requirement changed. | Claude (builder) |
| 2026-10-29 | ADR-015, the Phase 5 design, proposed (prompt 70, branch phase5/design): Alex's three decisions of 2026-10-29 recorded (a design pass first; the spreading condition checked both ways, a plane-jet row and a sensitivity sweep; placement by arrival maps), eight decisions put to Alex with probes under `docs/reports/probe70/` (tables `tables70.md`, the jet's half-widths and the breach's arrival maps as figures). Prediction (a), the plane jet's spreading rate within 15% of the model's literature value, holds on the coarse grid and fails on the row grid at a 0.1 U_j coflow (20% under), with the coflow carrying most of the gap on the coarse resolution; prediction (b), the breach at the top of the supply-intensity range on 160x60 leaving every sensor below threshold with the plume's width grown by under two, holds. Section 6 gains the row. Section 4's planned monitor contract is replaced by the ADR's section C when it is accepted; REQ-A01, A03 and A05 are proposed reworded in its section G. No module, generated region or requirement text changed. | Claude (builder) |
| 2026-10-29 | Prompt 70b, review 70 on ADR-015 (branch phase5/design): section A rewritten to a line source in decaying grid turbulence (Alex's decision on review B2), probed on 280x50 and 560x100 with predictions (c) and (d) committed before the run ((c) holds, (d) holds in the near field and at 50 M and fails at 100 M); section B reads the plume's edge (B3, every sensor outside the contour across the arms on 160x60 and at the file's inputs on 320x120); the latency rule per event, the set-cover search and the requirement trace (REQ-T14 proposed) stated. Section 6's row follows. No module, generated region or requirement text changed. | Claude (builder) |
| 2026-10-30 | Prompt 70c, review 70 round 2 on ADR-015 (branch phase5/design): the two primary papers (Warhaft 1984, Stapountzis et al. 1986) read and their plume widths digitised (`docs/reports/probe70/digitised70c.md`, by `digitise70c.py`); Warhaft's 52 M data lie on the Anand and Pope curve within 5% from 8 to 80 M, so VAL-024's reference is the data and prediction (d) is rescored against them with the same verdict (1.68, 1.32, 1.05, 0.87 and 0.80 of the measured width at 5, 10, 20, 50 and 80 M). The spill off the litho tool's top, where the gap sensors' nearest contour cells are set at 0.6 to 3 Lagrangian times over the arms, is stated as outside what the row tests, resting on VAL-020's carried limit (Alex, 2026-10-30, review B1); the threshold's stations follow (20, 50 and 80 M recommended, OPEN). The arrival map gains an events axis (ArrivalTracker takes the onsets). No module, generated region or requirement text changed. | Claude (builder) |
| 2026-10-30 | Prompt 70d, review 70 round 3 on ADR-015 (branch phase5/design): the line-source probe rerun at Warhaft's 2.5 cm (`line70.py --mesh 0.025`) so that model, data and curve share one mesh length; prompt 70c's 0.80 at 80 M mixed 2.54 cm and 2.5 cm, the records give 0.784 and 0.783, so prediction (d) holds in the near field and at 20 and 50 M and fails at 80 and 100 M. VAL-024's threshold is Alex's (2026-10-30): the width within 20% at 20 and 50 M, 80 M reported and recorded as a carried limit (the model's plume about a fifth narrower far downstream, near the returns), the options not taken in ADR-015 decision A. No module, generated region or requirement text changed. | Claude (builder) |
| 2026-10-30 | ADR-015 accepted by Alex (prompt 71, branch phase5/step0-val024, commit 0): A in the rounds of prompt 70, B to H as recommended on 2026-10-30, the counter's sample time OPEN until a counter is specified. Section 2: REQ-A01, REQ-A03 and REQ-A05 take the forms of ADR-015 G, and REQ-T14 is added (VAL-024's width clause, the allowance Alex's of 2026-10-30), its Verified By planned until the row is built. Section 4: the planned `AlertMonitor` block is replaced by ADR-015 C's contract, marked planned. No module, generated region or interface in `src/` changed. | Claude (builder) |
| 2026-10-30 | ADR-015 step 0 built (prompt 71, branch phase5/step0-val024). The Phase 4 coverage debt (the gate report's table Cv2): a test for each refusal and fallback of config.py, io_manager.py, mesh.py, forces.py, particles.py, staggered.py, solver_staggered.py, solver_transport.py, turbulence.py, time_integration.py, pressure.py and scalar_scheme.py that a test can reach. One defect found by them: `RunFile.write_transient_checkpoint` skipped its type check for a None state (only the previous level may be absent), now refused with the TypeError the docstring names. VAL-024: `configs/validation_line_source.yaml`, `validation/line_source.py` (the experiment's constants, the digitised widths of T8, the readers, the scalar march and the comparison), `validation.cases.load_line_source` and the presets `val024_280x50` and `val024_560x100`, the harness family `line_source` in `scripts/benchmark.py`, and `tests/test_line_source.py`. Section 2: REQ-S14 and REQ-T14 name the tests that verify them. The system map's line counts are regenerated. No interface of a `src/` module changed. | Claude (builder) |
| 2026-10-31 | ADR-015 step 2 built (prompt 73, branch phase5/step2-monitor). monitor.py (new): AlertMonitor (update, readings, alerts, latencies, state, restore), Alert, sensor_cells and SENSOR_FACE_RTOL moved from time_integration and re-exported there; its state carries every alert, not only the open ones, because the run file's table is replaced whole (section 4's monitor block). config.py: `thresholds: {iso_class: N}`, REQ-A03's second form, and `iso_class`. io_manager.py: AlertTable, write_alerts and read_alerts, /transport/alerts/; the checkpoint's carried arrays hold the monitor's state beside the tracker's. time_integration.py: the monitor called at step 0 and after every step on read-only fields (the initial fields made read-only), its readings the stored ones, alert_table, MarchStep.alerts and RunRecord.alerts; scripts/run_scenario.py prints the alerts. REQ-A06's Verified By names VAL-009's tests. The cascade rules' monitor row and the planned markers on config, mesh and solver_transport updated. Section 3 regenerated (monitor -> config, mesh; time_integration -> monitor). | Claude (builder) |
| 2026-11-01 | ADR-015 step 3 built (prompt 74, branch phase5/step3-arrival). monitor.py: ArrivalTracker (update, first_above, onsets, state, restore, record), contaminating_events and carries_contamination (a set that gives a segment a concentration counted, a clarification of ADR-015 D's list), ARRIVAL_STATE_NAMES, RUN_START; latencies changed to section D's rule (an alert open at an onset counts as the onset, no cut at the next onset), so the monitor and the map agree to the step; monitor now imports io_manager. io_manager.py: ArrivalRecord, write_arrival and read_arrival, /arrival/; discard_march drops it. placement.py (new, in part): arrival_from_frames, arrival_from_run, RunArrival. time_integration.py: every tier-1 run keeps the maps, carries the tracker's state in the checkpoint and writes /arrival/ at each checkpoint and at the end; RunRecord gains arrival, latencies and map_latencies; map_latencies; scripts/run_scenario.py prints each sensor's latency per event, the monitor's beside the map's. REQ-A04's Verified By names its test. Section 3 regenerated (monitor -> io_manager; placement -> config, io_manager, mesh, monitor). No change to the solve or march arithmetic. | Claude (builder) |
| 2026-11-01 | ADR-015 step 3 fix pass (prompt 74b, same branch). io_manager.py: `real_number` (was private, and copied in monitor), `checked_thresholds` and `checked_onsets` public, the one check of the class thresholds and the onsets that reach the arrival maps; `ArrivalRecord` also refuses a non-finite `t_final`, a negative threshold or onset and bool arrays. monitor.py: the tracker's and `latencies`' inputs go through them (`latencies` now refuses a negative onset); its private copies removed. placement.py: `arrival_from_frames` takes its thresholds and onsets through them; its docstrings state that the frames' map misses cells at or above their threshold only between two frames. REQ-A04's requirement text gains the onset definition (ADR-015 G, accepted by Alex). The io_manager cascade row names monitor and placement as consumers. Section 3 regenerated. No change to the solve or march arithmetic. | Claude (builder) |
| 2026-11-02 | ADR-015 step 4 built (prompt 75, branch phase5/step4-placement). placement.py: latency, detection_units (the unit is (scenario, event, class), section D's clarification), Units, exclude_units, score and Score (worst case, capped mean, undetected count, coverage), given_layout, candidates (walls, ceiling, obstacle tops and sides by standoff, free; cells beside an inlet, outlet or vent face of any interval excluded), search and Layout (argmin, every pair, the worst-case set cover by a threshold sweep with the distinct and maximal masks counted, greedy with exchanges for the mean), rank; RunArrival gains event_names, t_final and fallback (why /arrival/ was not used); placement now imports boundary_registry and staggered. config.py: the placement section (PlacementSpec, MOUNT_SURFACES, PLACEMENT_RULES). time_integration.py: FLOW_FREE_SECTIONS gains placement. The product file and its vents, L1 and L2 copies state a placement section. REQ-A05's Verified By names its tests. Section 3 regenerated. No change to the solve or march arithmetic. | Claude (builder) |
| 2026-11-03 | ADR-015 step 4 fix pass (prompt 75b, same branch), from review 75 and test 75. io_manager.py: `RESTART_EXCLUDED_SECTIONS = ("placement",)`, removed whole from the restart hash beside `RESTART_EXCLUDED_KEYS` (the orchestrator's decision of 2026-11-03: the section is analysis read after a run, so a run file written before it restarts under the product configuration, which review 75 S1 and test 75 S1 found refused); the refusal's message names the section. Section 3 regenerated. No change to the solve or march arithmetic. | Claude (builder) |
| 2026-11-03 | ADR-015 step 4 fix pass, continued (prompt 75b). placement.py: `Units` gains `frame_resolved` (per unit), `Score` gains `frame_resolved` and `Layout.frame_resolved` reads it, so a score or layout built on a Phase 4 or sweep file's rebuilt maps says so; `detection_units` refuses a resolution that is neither flag; a searched layout's cells are sorted by (j, i); `_maximal` tests containment in chunks of `_MAXIMAL_CHUNK` rows, the same masks with a bounded working array. Section 3 regenerated. No change to the solve or march arithmetic. | Claude (builder) |
| 2026-11-05 | ADR-015 step 5, item 0 (prompt 76, branch phase5/step5-gate). placement.py: a cell within the standoff of an opening is not a candidate, the free set included (`_openings` in place of `_beside_openings`, `_distance_to`); on 320x120 the rule as first built mounted sensors in the open doorway, under the supply and at the hood. Section 3 regenerated. No change to the solve or march arithmetic. | Claude (builder) |
| 2026-11-07 | ADR-015 step 5, prompt 76b (same branch), Alex's decisions of 2026-11-07. config.py: `MOUNT_STAND` ("stand") joins MOUNT_SURFACES; PlacementSpec gains `stand_height` (required with a stand) and `all_clear`; the product file and its three copies state the stand, its 0.3 to 1.2 m band and one all-clear sensor. placement.py: `candidates` takes every scored scenario's configuration, excludes source boxes and their standoff, and offers stand cells; `scenario_end`, `clear_times`, `clear_units`, `ClearUnits`, `clear_score`, `ClearScore`, `room_clear`, `add_all_clear`, `search_roles` and `Roles` (section D's "Two roles"). `configs/scenario_seal_leak.yaml`, the fifth reference scenario. Section 3 regenerated. No change to the solve or march arithmetic. | Claude (builder) |
| 2026-11-08 | ADR-015 step 5, prompt 76c (same branch), Alex's decisions of 2026-11-08. The product file and its three copies state the stand band 0.1 to 1.2 m and `all_clear` 0 (the all-clear position carried open; the code stays). placement.py: `flow_switches` and `after_flow_switch`, the latency tables' marker "after the flow switch"; placement now imports `scenarios.flow_fingerprint`, so scenarios.py serves placement. Sections 1 and 3 regenerated. No change to the solve or march arithmetic. | Claude (builder) |
| 2026-11-08 | ADR-015 step 5, prompt 76d (same branch), round 2's findings. placement.py: `candidates` refuses a configuration whose own mesh is not the one given (grid, domain and obstacles) and ignores a `stand_height` given without `stand` (checked, not used), so the spec of a record made before the stand can be passed on; `after_flow_switch` states that a switch at the onset counts. Tests for the all-clear computation's per-class thresholds, the stand's SOLID rule, the sequential search, `add_all_clear`'s refusals and the seal leak's file. Section 3 regenerated. No change to the solve or march arithmetic. | Claude (builder) |
| 2026-11-05 | ADR-015 step 5 and the Phase 5 gate (prompt 76, branch phase5/step5-gate): the four reference scenarios on 320x120 with their arrival maps and alert tables, `docs/reports/phase5_alert_report.md`, `docs/reports/phase5_alert_system_report.md` and `docs/reports/probe76/`. The ADR-015 row reads built; placement's cascade row names the generator in place of the planned script. No requirement's text changed. The runs equal the Phase 4 gate's bitwise, so no change to the solve or march arithmetic. | Claude (builder) |
| 2026-11-10 | The Phase 5 gate: Alex's verdict CONDITIONAL PASS, Phase 4's condition 1 carried (`docs/reports/phase5_alert_system_report.md`, "The decision"). Section 2: REQ-A07 added, the reporting half of the gate report's all-clear proposal; the search half not adopted. `tests/test_system_map.py`'s identifier range widened to REQ-A07. No module or interface changed. | Claude (orchestrator) |
| 2026-11-12 | ADR-016 (Proposed), the conservation budget of the implicit transport solve (prompt 78, branch feature/conservation-budget; Alex's decision of 2026-11-12). scalar_scheme.py: ImplicitResult.leftover and implicit_step's leftover_bound, absent the max-norm stop bit for bit. solver_transport.py: MassBudget.leftover, supplied() and leftover_relative(), the residual defined with the leftover, the per-step share, ConservationBreachError and restore_budgets' refusal of an unknown leftover. config.py: transport.conservation_limit and transport.leftover_share, required. io_manager.py: BUDGET_TERMS gains leftover; rows read by the file's terms. time_integration.py: a restart from a checkpoint without the leftover refused first. scripts/run_scenario.py: exit 1 on a breach, the leftover in the summary. REQ-T05's Verified By names the tests. Section 4's config, scalar_scheme, solver_transport, time_integration and io_manager contracts and section 3.2's config and solver_transport rows updated; the generated regions regenerated. No requirement's text changed. | Claude (builder) |
| 2026-11-12 | Phase 4's condition 1 met (Alex): the budget residual is the implicit diffusion solve's unfinished Jacobi iteration (prompt 77, PR 106). Section 2: REQ-T05's rationale replaced by its stated basis (ISO 14644-1 Class 5 counter resolution) and the remedy Alex chose (booked, budgeted per step, refused at the limit; prompt 78). The requirement's text and value are unchanged. No module or interface changed yet. | Claude (orchestrator) |
| 2026-11-12 | Prompt 78b, round 1's fixes on the conservation budget (same branch). scalar_scheme.py: `implicit_step` refuses a bool `leftover_bound` with a TypeError. Section 3.2's scalar_scheme row now names what the leftover_bound and `ImplicitResult.leftover` mean for turbulence and the transport solver; section 4's `implicit_step` contract states the TypeError and that a per-cell step is not read in a SOLID cell. validation/cases.py: `load_line_source` reads `transport.conservation_limit`, and its `MASS_IMBALANCE_FRACTION` constant is removed. No requirement's text changed. | Claude (builder) |
| 2026-11-14 | ADR-016 accepted (Alex), the margin of ten included; prompt 79 (PR 109) ran the product grid and the sweep on it, no gate conclusion changed. No module or interface changed. | Claude (orchestrator) |
| 2026-11-14 | Prompt 81 (cumulative counting) and its fix pass, prompt 81b, on branch phase5/cumulative-counting. Section 2: REQ-A01's reading is the channel's cumulative sum (REQ-A03 states how it is formed); REQ-A03's and REQ-A07's Verified By name the tests of the marks, the refusals and `clear_units` on the sum. Section 3.2: the monitor, placement and io_manager rows (the alerts' reading, the unit's index the channel, the third restart break). Section 4: `counting` is a required field, with no default, of `RunArrival` (now before `fallback`), `Units`, `ArrivalRecord`, `AlertTable` and `RecoveryRecord`; `ClearUnits` and `Layout` gain it; `search_roles` refuses detection and all-clear units of two countings and `rank` layouts of two, as `detection_units` refuses maps of two. | Claude (builder) |
| 2026-11-15 | Prompt 85, the Phase 6 design pass (branch phase6/design): ADR-017 (Proposed) added to section 6; REQ-N03 restated to two levels and REQ-S06's restatement pointed to, both marked for Alex's acceptance with the 2026-04-15 text standing until then; the csolver/ cascade row points to ADR-017's `core/`. No module or interface changed. | Claude (builder) |
| 2026-11-16 | ADR-017 accepted (Alex). Section 2: REQ-N03 and REQ-S06 take the restated texts, the proposal marks and the 2026-04-15 texts removed, each row naming what it replaced; level 1's scale for a sum stated (ADR-017 G, review 85 S1). Section 3.2: the csolver/ row becomes core/. Section 5's scope lines and section 6's ADR-005 and ADR-017 rows follow the acceptance; the 3D model is Phase 8. No module or interface changed. | Claude (orchestrator) |
| 2026-11-16 | Prompt 86, Phase 6 step 1 (branch phase6/toolchain): section 3.2's core/ row as built (the CMake, the nanobind module and its install route, the `reduce` module); REQ-N03's verification names the parity tests built. No module under src/ or interface changed. | Claude (builder) |
| 2026-11-16 | Prompt 86b, round 1's fixes on Phase 6 step 1: section 3.2's core/ row says the sum is `np.sum` bit for bit on aligned arrays and that the binding refuses an unaligned one. No module under src/ or interface changed. | Claude (builder) |
| 2026-11-16 | Prompt 87, Phase 6 step 2a (branch phase6/scalar-flux): section 3.2's core/ row adds `layout`, `grid` and `scalar`'s explicit flux. No module under src/ or interface changed. | Claude (builder) |
| 2026-11-18 | Prompt 87b, round 1's fixes on Phase 6 step 2a: section 3.2's core/ row says `Grid2` refuses faces or nodes that are not finite and strictly increasing along a direction, with a `ValueError` naming it. No module under src/ or interface changed. | Claude (builder) |
| 2026-11-19 | Prompt 88, Phase 6 step 2b (branch phase6/scalar-implicit): section 3.2's core/ row adds `scalar`'s implicit solve and `reduce.blocked_dot`; REQ-N03's verification names step 2's parity tests. No module under src/ or interface changed. | Claude (builder) |
| 2026-11-19 | Prompt 89, Phase 6 step 2c (branch phase6/scalar-perf): section 3.2's core/ row adds `lanes`, the loop style of the core's kernels, `reduce.block_dot` and `grid`'s `solid_flags()`, and says the kernels of `scalar` were restructured with no value changed. No module under src/, no signature the binding exposes and no interface changed. | Claude (builder) |
| 2026-11-19 | Prompt 88b, round 1's fixes on Phase 6 step 2b: section 3.2's core/ row gives the CG rule with its scope (the reference's count at the configuration's tolerance, the counts reported near rounding) and says `reduce.blocked_dot` refuses a block of zero and arrays of different lengths with a `std::invalid_argument`. No module under src/ or interface changed. | Claude (builder) |
| 2026-11-20 | Prompt 89b, round 1's fixes on Phase 6 step 2c (branch phase6/scalar-perf): section 3.2's core/ row records that the core builds for `-march=x86-64-v3` (Alex's decision, ADR-017 A), that the flux's limited QUICK face value is a block, that `grid::solid_flags()` returns masks and that `lanes::masks_where_not` refuses flags of another length. The `out` contract of `implicit_step` (no overlap with an input) is stated in its header, which prompt 89's row of this history did not say. No module under src/ and no signature the binding exposes changed. | Claude (builder) |
| 2026-11-20 | Prompt 90, Phase 6 step 3a (branch phase6/class-step): section 3.2's core/ row adds `transport`, one class step with its budget and breach test, `reduce.buffered_sum` and the refusal of a `held` of another length. No module under src/ and no interface of one changed; the binding imports `src.solver_transport` for the exception and the budget type it returns. | Claude (builder) |
| 2026-11-21 | Prompt 90b, round 1 of Phase 6 step 3a (branch phase6/class-step): section 3.2's core/ row records that the binding hands each class's budget out as a dict of its ten terms by name, takes them back the same way, raises `_cfdcore.ConservationBreach` where it raised the reference's `ConservationBreachError`, reads `dt` and `size_class` as the reference does, and imports nothing from `src` (ADR-017 B); `tests/core_mapping.py` makes `MassBudget` and `ConservationBreachError` of that data until step 6's `src/core_backend.py` holds the mapping. The consumer and stability cells of the core/, staggered.py, boundary_concentration.py and solver_transport.py rows name what the binding and the mapping read (review 90 S5). No module under src/ and no interface of one changed. | Claude (builder) |
| 2026-11-22 | Prompt 91, Phase 6 step 3b (branch phase6/march): section 3.2's core/ row adds `channels`, `arrival`, `recovery` and `march` (the run object `March2`, its calls against ADR-017 B's exchange table in `docs/reports/phase6_march.md` section 1), and its consumer cell `tests/test_core_march.py`, the march's half of `tests/core_mapping.py` and `tests/core_driver.py`, the driver that steps a scenario's march through the core. No module under src/ and no interface of one changed. | Claude (builder) |
| 2026-11-23 | Prompt 91b, round 1 of Phase 6 step 3b (branch phase6/march): section 3.2's core/ row records that `March2`'s restore, interval and march read the step count, the times and the plan's counts as `dt` is read (a bool, a float where a count is read, a time that is not finite and a negative step count are refused), that `March2` and `TransportSolver2` read their solver's arguments in one place, that a march stopped by a breach or a refused step leaves the run finished and half a step taken, and that the driver reads the stop reason. The consumer cells of `monitor.py` and `time_integration.py` name `tests/core_mapping.py`, `tests/core_driver.py` and `tests/test_core_march.py`, and `time_integration.py`'s contract says the core's march copies `_Run.march`'s loop, `IntervalPlan.time` and `RecoveryTracker`. The three departures from ADR-017 B's exchange table (the faces and the eddy viscosity cross with each interval, a `restore` starts every march, a breach is returned and raised on the Python side) are recorded in the core/ row and `docs/reports/phase6_march.md`, and ADR-017 B is not amended: steps 4 and 5 bring the flow state into the run and change the first. No module under src/ and no interface of one changed. | Claude (builder) |
| 2026-11-23 | Prompt 92, Phase 6 step 4a (branch phase6/momentum): section 3.2's core/ row adds `momentum` (`MomentumPredictor2`: the steady path of `MomentumPredictor.predict` and `stencil_viscosity`, bit for bit; the refusals; a transient argument refused), its consumer cell `tests/test_core_momentum.py` and the predictor's construction in `tests/core_mapping.py`, and its contract the edge conditions' form and order; momentum.py's consumer cell names the core's copy. No module under src/ and no interface of one changed. | Claude (builder) |
| 2026-11-23 | Prompt 92b, round 1 of Phase 6 step 4a (branch phase6/momentum), on Alex's decision of 2026-11-23: section 3.2's core/ row records that `momentum` takes the number of directions as a parameter, as the core's other modules do (ADR-017 decision 4, its note), so that it is ready to generalise to the true 3D model, where each component has two transverse directions; what needs a pair of directions is written per ordered pair of a component and a transverse direction, and every value is bit for bit as before. The binding's predictor refuses a width, a wall distance, rho, mu or alpha out of range and a bool where a number is read; the core's calls refuse arrays of another length. No module under src/ and no interface of one changed. | Claude (builder) |
| 2026-11-24 | Prompt 93, Phase 6 step 4b (branch phase6/pressure): section 3.2's core/ row adds `multigrid`, `dense` and `pressure` (`PressureCorrector2`, `Multigrid2`), the pressure correction at two kinds of parity and the conjugate gradients at the reference's count; its consumer cell tests/test_core_pressure.py and the corrector's construction in tests/core_mapping.py, its contract the orders the binding is handed and the breakdown's attributes; the consumer cells of pressure.py and multigrid.py name the core's copies. `dense` is a module ADR-017 C's table does not list: it holds the pseudo-inverse the table puts in `multigrid`. The modules are instantiated at three directions by core/tests/test_three_directions.cpp alone. No module under src/ and no interface of one changed. | Claude (builder) |
| 2026-11-24 | Prompt 93b, round 1 of Phase 6 step 4b (branch phase6/pressure): requirements.txt pins NumPy to its minor version (`numpy~=2.4.4`; Alex, 2026-11-24), since the reference's exact results depend on NumPy's order of operations; section 3.2's core/ row reads the pseudo-inverse by its condition (Alex, 2026-11-24) and names tests/decimal_inverse.py. REQ-N03 is not amended: prompt 93b's amendment was conditional on the pseudo-inverse's criterion and the corrected field's, and the second failed its measurement (`docs/reports/phase6_pressure.md`, section 3). ADR-017 C's table gains `dense`. No module under src/ and no interface of one changed. | Claude (builder) |
| 2026-11-25 | Alex's decisions after prompt 93b (orchestrator's records, branch phase6/pressure): REQ-N03 level 1 judges a pseudo-inverse against its condition on the operator's range times n eps, with an extended-precision referee (the criterion prompt 93b set before its runs, held on all 269 systems), and judges a chain of blocks block by block, each given the same inputs, the chain's own differences reported and judged at level 2. No scale is adopted for a corrected velocity: its correction given p' is a block of the first kind, bit for bit, and p' is judged by the CG rule. No module or interface changed. | Claude (orchestrator) |
| 2026-11-25 | Prompt 94, Phase 6 step 5a (branch phase6/turbulence): section 3.2's core/ row adds `elementary`, `positions`, `turbulence` and `walls` (`KEpsilon2`, `TurbulenceBoundary2`), its consumer cell tests/test_core_turbulence.py and the mapping's additions, its contract the attributes, orders and constants the binding reads. Alex's decision of the same day, recorded as his: the core calls the C library's log and pow, and the blocks that call one are compared bit for bit with NumPy's AVX-512 loops off, what the loops change being reported (`docs/reports/phase6_turbulence.md`, section 4). `elementary` and `positions` are modules ADR-017 C's table does not list. No module under src/ and no interface of one changed. | Claude (builder) |
| 2026-11-25 | Prompt 94b, round 1 of step 5a (branch phase6/turbulence): section 3.2's core/ row states the CG rule's scope (the states a run produces, not states planted over many decades), restates Alex's target (the Python reference at the x86-64-v3 level, NumPy's AVX-512 loops off) and adds `advance`'s checks of what it forms and the model's `tol` and `max_iter` bounds. ADR-017 G records the decision on the elementary functions. No module under src/ and no other interface changed. | Claude (builder) |
| 2026-11-25 | Prompt 95, Phase 6 step 5b (branch phase6/flow): section 3.2's core/ row adds `stopping` (`StoppingRule2`) and `flow` (`Flow2`), `walls`' outlets, `turbulence`'s relaxation and conditions' checks (moved from the binding) and `elementary`'s `exp`; its consumer cell tests/test_core_flow.py, the mapping's `flow_modules`, `flow_solver` and `flow_error` and the driver's `CoreSolver`; its contract the driver's copy of `solve_steady`'s lines and the names the binding reads. ADR-017 C's table gains the `elementary` and `positions` rows. Every whole solve of the step's gate (the 80x30 and 160x60 product room and the 40x40 cavity from rest, the door leak's open state warm-started from its closed one) stops for the reference's reason at the reference's outer count, every flow field inside its measured spread (`docs/reports/phase6_flow.md`). No module under src/ and no interface of one changed. | Claude (builder) |
| 2026-11-26 | Prompt 95b, round 1 of Phase 6 step 5b (branch phase6/flow): section 3.2's core/ row: `StoppingRule2` and `Flow2`'s rule tuple carry the reference's two rule versions beside the window, so that the core holds no copy of them; `Flow2` reads a fixed viscosity once when it is built; a chunk returns the k-epsilon step's fall-backs and convergence per outer iteration and the failing iteration's record; `restore` under velocity_step returns its own status. Its consumer cell tests/test_core_flow.py gains the solves where continuity binds the stop, the small room and the channel with pressure outlets, the planted failures and the callbacks; the driver's `CoreSolver` logs the step's two warnings and records a refused scale as the reference does. ADR-017 B's rows are not edited here (step 6 records the exchange's departures). No module under src/ and no interface of one changed (`docs/reports/phase6_flow.md`, section 6). | Claude (builder) |
| 2026-11-26 | Prompt 96, Phase 6 step 6a (branch phase6/backend): the key solver.backend (`reference` or `core`, ADR-017 E) on the config row of section 3.2, in the run file's restart hash and the flow inputs; a row for the new module `src/core_backend.py` (tests/core_driver.py and tests/core_mapping.py moved into it, the mentions of both in section 3.2 renamed), whose lazy imports section 3.1 counts as a cycle with time_integration; section 4's monitor contract adds `AlertMonitor.update_from_readings`, the one interface change outside the new module. `time_integration` builds `CoreRun` and every steady solver through `core_backend.steady_solver` under the key; under `reference` every result is as before (`docs/reports/phase6_backend.md`). | Claude (builder) |
| 2026-11-26 | Prompt 96b, round 1 of Phase 6 step 6a (branch phase6/backend): review 96 and test 96. `scripts/compare_runs.py`: a class field (the concentration per frame and pointwise, the sensor channels, the leftover's change) between its spread and its limit is read as beyond the limit and its line says why, since an outer count one apart moved the class fields by 2.7e-11 at most in prompt 85's probe (flow fields keep the outer-count rule; ADR-017 H); a decision is equal only when it falls at the same step or frame, so times in steps and clear times are compared by the index they fall on and a move between the last two frames is one; a latency of the placement is read from its own event's onset and each run's own steps; a NaN residual fails the closure; a decision item says how many entries each run reached. `config.py`: `SimConfig.with_backend` names the backend in the mapping and a scenario's base (`validation.cases.with_backend` calls it and looks for the module); `check_backend` no longer looks for `_cfdcore`, `check_core_module` does, where a core solver or march is built. `src/march_records.py` (new: `IntervalPlan`, `MarchStep`, the 100:1 constants, `copies_of`, `RecoveryTrackerView`, which `time_integration` still names); `core_backend.CoreMarch` is the core's march as a mixin and `time_integration.CoreRun` is `CoreMarch` and `_Run`, so core_backend imports nothing of time_integration and the map reads no cycle; `solver_staggered.STOP_REASONS` and `field_digest` are public; `_Run.flush` is public. Every comparator item and the placement are pinned by a planted test, and tests/test_core_backend.py gains the batched restart, the monitor's route and the harness row. |
| 2026-11-27 | Prompts 97 and 97b, Phase 6 step 6b (branch phase6/end-to-end): REQ-N03's verification adds level 2 as measured (`docs/reports/phase6_end_to_end.md`): the five product scenarios on 320x120 and the probe's two 160x60 runs on each backend, every decision, every flow stop and every field in ADR-017 H's first tier; the placement and the sixteen steady rows of record kept on the core. The 320x120 band exceeded two limits under `diffusion_tol` x 0.99 (Jacobi stops flipped by one sweep after the release, prompt 97b's probe); ADR-017 H's limits are unchanged on Alex's decision of 2026-11-27, resting on 320x120 on ten times one flipped stop's measured effect, with the 320x120 spread a dated record in the as-built note and the run file's per-step sweep counts carried to step 7. No interface, module or contract changes. |
| 2026-11-28 | Prompt 97's correction (branch phase6/end-to-end): `scripts/compare_runs.py` refuses a band whose spread exceeds its limit (`check_band`, called by `compare`); on 320x120 the class fields are read against the probe's spread, the flow fields and sensor channels against the 320x120 spread (ADR-017 H's note, Alex 2026-11-28). REQ-N03's verification says so. Every comparison of step 6b made again; no verdict moved. |
| 2026-11-28 | Prompt 98, Phase 6 step 7's first pass (branch phase6/cuda-design): section 3.2's core/ row gains the CUDA module of `CFD_CORE_CUDA` and its test; ADR-018 (the CUDA design) Proposed on the pass's measurements (`docs/reports/phase6_cuda_design.md`). No interface of `src/` changed and no requirement's text changed. | Claude (builder) |
| 2026-11-29 | Prompt 98b, round 1 of Phase 6 step 7's first pass (branch phase6/cuda-design): ADR-018 Accepted on Alex's six answers (bit for bit first; the elementary functions' device form from Arm's optimized-routines, the CPU core keeping the system C library; the `cuda` backend for the stages ported so far; the sweep counts in the run file as the first port prompt; single precision's margin a quarter; WSL2 the platform of record) and section 6 lists it. The probe's parity comparison counts by bits and its profile's window starts at the onset (`docs/reports/phase6_cuda_design.md`). `CFD_REQUIRE_CUDA=1` turns the `cuda` tests' skip into a failure; `scripts/build_core.sh` reads `CFD_CORE_CUDA` as CMake does. No interface of `src/` changed and no requirement's text changed. | Claude (builder) |
| 2026-11-29 | Prompt 99, Phase 6 step 7's second pass (branch phase6/sweep-counts): section 4's io_manager contract gains `write_sweep_counts`, `read_sweep_counts` and `SweepCounts` (`/transport/sweeps/`: steps int64, sweeps int32 and capped bool per step and class, ADR-018 I), `discard_after` trims them, and `write_config`, `read_config`, `check_restart` and `restart_hash` take a `cuda` run's stages on the device (`device_stages`, hashed only when given, so every other hash is unchanged); the config row's `solver.backend` gains `cuda` (ADR-018 J) and `check_core_module` its backend; the core/ row records `_cfdcore` built with `CFD_CORE_CUDA` and `cuda_device()`; the core_backend row records `require_core(config)`, `DEVICE_STAGES` and the core's sweep rows. `scripts/compare_runs.py` counts the flipped stops and reads a class field's middle tier by them (`count_flips`, `FlipReading`, `ONE_FLIP`). |
| 2026-11-29 | Prompt 99b, round 1 of Phase 6 step 7's second pass (same branch): `scripts/compare_runs.py` keys `ONE_FLIP` by the room as well as the grid (`room_fingerprint`, `PRODUCT_ROOM`, `one_flip_effect`; `FlipReading` carries the effect and the reason it is missing instead of the grid) and reports `bitwise["sweep counts"]` as None, printed unknown, for two files without counts; `time_integration.run` writes the sweep counts of a restart only where the file holds every step to its checkpoint's, so a file from before prompt 99 stays unknown; `scripts/benchmark.py` records `params.device_stages` under `cuda`. |
| 2026-11-29 | Prompt 100, Phase 6 step 7's third pass (branch phase6/device-run): section 3's core/ row adds the device's run object, the reduction plans, the planted solve recorded as a CUDA graph with its stop on the device, the shared face value, `CFDCORE_SHARED` and `CFDCORE_BIT_CAST`, and `reduce::max_norm` (ADR-018 A, E, F and G as built); `scripts/compare_runs.py`'s `room_fingerprint` hashes the whole transport and particles sections beside the room, so `PRODUCT_ROOM` is the five product scenarios' setting and the base file reads unmeasured (check 99b). No interface of `src/` changed. |
| 2026-11-30 | Prompt 100b, round 1 of Phase 6 step 7's third pass (same branch): `scripts/compare_runs.py`'s `room_fingerprint` hashes the `fluid` section whole beside the room, `transport` and `particles`, so `PRODUCT_ROOM` is `b04c9c50f80eee39` (ADR-017 H corrected); `core/cuda`'s `device_resources::record` ends the capture when the work throws (`detail::capture_guard`, `detail::graph_owner` in `run_internal.cuh`), which the planted solve's graph shares; the shared mark's comment (`lanes.hpp`) and CLAUDE.md say that a dropped mark fails the build under `-Werror` alone; the reduction plans' header names the one case where a NaN's payload is not the host's; twelve more `cuda` tests; the probe times the device after holding it busy (ADR-018 F, round 1). No interface of `src/` changed. |
| 2026-11-30 | Prompt 101, Phase 6 step 7's fourth pass (branch phase6/device-class-step): section 3's core/ row adds the class step on the device (`cuda::transport::solver`, one CUDA graph per class with nested conditional nodes, the fused Jacobi iteration), the sum batches, the run object's interval arena, the shared per-element headers `scalar_cells.hpp` and `transport_cells.hpp`, `transport::step_record::leftover_sums`, `transport::solver::check` and its accessors, and the module's `DeviceTransportSolver2` and `DeviceError`; no contract under `src/` changes and the `cuda` backend's stages stay empty (ADR-018 B, C, F and G as built). Round 1 (prompt 101b, 2026-11-30): the step's host buffers live in the solver's state, a third Jacobi form (`unrolled`, `set_unroll`) beside the fused default, and a failed call's error no longer left for the next launch (`status_of`); the tests gain the empty room, the reset after a cap, a chunk's breach and the binding's Python paths; ADR-018 F restates where the time goes from `docs/reports/probe101/tables101.md` T11 to T13 and G records Alex's decision on the shared marks. |
| 2026-12-01 | Prompt 102, Phase 6 step 7's fifth pass (branch phase6/device-march): section 3's core/ row adds the march on the device (`cuda::march::run`), the class step's classes-together form, the shared `march_cells.hpp` and the module's `DeviceMarch2`; the core_backend row and the components table record `DEVICE_STAGES = ("march",)` and `core_march`'s choice of `DeviceMarch2` under cuda; section 4's io_manager contract records the stage list a cuda run now writes. No interface under `src/` changes: the scenario runner, the monitor, the frames, the checkpoints and the restart are the orchestration's own (ADR-018 A, F and J as built). Round 1 (prompt 102b, 2026-12-02, same branch), after review and test 102 (both Suggestions only) and Alex's decision of 2026-12-01: the two forms of the march's sums that lost (the leaves forming their own terms, prompt 101's three kernels a batch) are removed; five rules of the march that no test failed for are pinned (the hold's within-spec reading at equality, a refusal in the first class, a threshold of zero in a SOLID cell, and the device's own recovery and 100:1 tests at equality); the breach's state after the stop is compared in the parity module; the three CPU kernels the branch rewrote are checked against the vectorisation report and main's time; ADR-018 says the host waits twice a chunk; `core_backend.py`'s march helpers are typed `MarchCore`, the CPU core's march or the device's (`type MarchCore`), and the module's shape for `DeviceMarch2.shape` is the one key `outer_while`. No interface of `src/` changes beyond the type. |
| 2026-12-02 | Prompt 103, Phase 6 step 7's sixth pass (branch phase6/device-pressure): section 3's core/ row adds the pressure correction on the device (`cuda::pressure::solver` and `corrector`, the module's `DevicePressureCorrector2` and `DeviceMultigrid2`), the CPU core's `pressure::correction<D>`, `solve_status::device_error` and `flow::modules::correction`, and `Flow2`'s `device`; the core_backend row and the components table record `DEVICE_STAGES = ("march", "pressure")` and the device's corrector built under cuda. No contract under `src/` changes beyond the stage list a cuda run writes, which section 4's io_manager contract already carries (ADR-018 A, F, G and J as built). | Claude (builder) |
| 2026-12-02 | Prompt 103b, round 1 of the pressure correction on the device: no interface under `src/` or section 4 changes. `cuda::pressure::corrector` gains `forget_second_recording`, a test seam for the state a failed second recording leaves, and the option's two graphs are both required current before a replay; the stage prose of `src/config.py` and `src/io_manager.py` names the pressure correction beside the march. ADR-018 C, F, G and K record the NaN's sign, the form of the coarsest pseudo-inverse reopened, the transcription kept and the rule for changes under `core/` (also in CLAUDE.md). | Claude (builder) |
| 2026-12-03 | Prompt 104, Phase 6 step 7's seventh pass, first half (branch phase6/device-elementary): section 3's core/ row adds the C library's `log`, `exp` and `pow` on the device (`cuda::elementary`, from Arm's optimized-routines, the files taken in `core/cuda/third_party/`) and the momentum predictor on the device (`cuda::momentum::predictor`, the module's `DeviceMomentumPredictor2`), and `MomentumPredictor2.coefficients` returns the source too. No contract under `src/` or section 4 changes, and the `cuda` backend's stage list does not (ADR-018 D and G as built). | Claude (builder) |
| 2026-12-03 | Prompt 105, Phase 6 step 7's seventh pass, second half (branch phase6/device-flow): section 3's core/ row adds the turbulence model, the walls, the stopping rule and the outer iteration on the device (`cuda::turbulence::model`, `cuda::walls::boundary`, `cuda::flow::solver`, the module's `DeviceKEpsilon2`, `DeviceTurbulenceBoundary2` and `DeviceFlow2`) and the hand-over to the march on the device; the core_backend row records `DEVICE_STAGES = ("march", "flow")`, the device's flow solve built under cuda and kept for the march, and `COARSEST_ON_HOST`; section 4's io_manager contract names the stage list a cuda run now writes, `["march", "flow"]`; no signature under `src/` changes (the time integration keeps each solve's device flow solve inside `_Run` and hands it to the march). The stage prose of `src/config.py`, `src/io_manager.py` and `src/time_integration.py` names the flow solve (ADR-018 A, C, F and J as built). | Claude (builder) |
| 2026-12-05 | Prompt 106, Phase 6 step 7's eighth item opened (branch phase6/fp32-ceiling): no interface, module or contract changes, and nothing under `src/` or `core/`. The device's code was run under compute-sanitizer (no error of ours found; the tools cannot run the graph-driven tests whole under WSL2) and single precision's ceiling measured (ADR-018 H as measured; round 1's row below restates the ceiling on the wall of record); the probes are in `docs/reports/probe106/`. | Claude (builder) |
| 2026-12-05 | Prompt 106b, round 1 of single precision's ceiling: no interface, module or contract changes, and nothing under `src/` or `core/`. On the wall of record the Jacobi sweeps' ceiling reaches a quarter on both readings of the margin, at zero time only; the flux and the sweeps in float on the CPU core both fail the band, so no stage moves to single precision (ADR-018 H). compute-sanitizer with the context kept runs part of the graph-driven tests and reports a true error planted in a loop body; each report is sorted by its evidence (ADR-018 K item 8, CLAUDE.md's sanitizer rule). The probes and round 0's run scripts are in `docs/reports/probe106/`. | Claude (builder) |
| 2026-12-05 | Prompt 107, before Phase 6 step 7's ninth item (branch phase6/host-work): section 3's map gains `src/device_lock.py` (the shared device's lock, prompt 107); the core_backend, monitor, time_integration and io_manager rows of section 3.2 and the monitor and io_manager contracts of section 4 record `AlertMonitor.update_from_chunk`, `CoreMarch.flush` and its writer's thread, `_Run.write_alert_table`, and `/config`'s `device_resumes` with `RunFile.write_device_resumes` and `read_device_resumes`. The binding's `DeviceMarch2.march` releases the GIL while it waits; scripts/run_scenario.py runs a `cuda` scenario in a child under the lock and resumes it after the device's error 719; scripts/benchmark.py takes the lock under `--backend cuda`; scripts/compare_runs.py gains `file_differences` and `RUN_RECORD_ATTRS`. Every run file of the ten scenario pairs and both restarts is origin/main's byte for byte; the reference's code paths are unchanged (`docs/reports/phase6_host_work.md`). | Claude (builder) |
| 2026-12-06 | Prompt 107b, round 1 of the host's work and the shared device's safeguards (branch phase6/host-work): section 3.2 gains `device_lock.py`'s row and `scripts/run_scenario.py` among `core_backend`'s consumers. `device_lock.inherited_fd` now refuses a descriptor that is not the lock's file (device and inode); the runner's resume record names the point a restart begins from (a steady checkpoint of a state the file already holds is not one), and a later `--restart` that dies adds to `/config`'s `device_resumes`. Prediction (b) is scored FAILS on tables106 T8's reading (0.602). Nothing under `core/` changes (`docs/reports/phase6_host_work.md`, "Round 1"). | Claude (builder) |
| 2026-12-07 | Prompt 108, Phase 6's gate (branch phase6/gate): section 3's core/ row records the device form of the coarsest pseudo-inverse removed (`shape::coarsest_on_host`, the one-block eigensolver, `cuda::pressure::pseudo_inverse` and its binding, `core_backend.COARSEST_ON_HOST`), the host's eigensolver between two launches wherever there is a coarsest level, and `has_coarsest`; the core_backend row records the scenario runner's interrupt (a grace period before a kill) and its child's end with its runner. Every run file of the ten scenario pairs and both restarts is compared with origin/main's (`docs/reports/phase6_gate_report.md`). | Claude (builder) |
| 2026-12-09 | Prompt 108b, round 1 of Phase 6's gate (branch phase6/gate): `scripts/run_scenario.py`'s wait for its child counts the runner's interrupts in a SIGINT handler of its own and polls the child (`Interrupts`, `wait_for`; `stop_child` takes the count), so a second interrupt at any time after the first kills the child (review 108 S1), and refuses a `CFD_RUN_PARENT` that is not a process id; `core_backend.turbulence_state`, which had no caller, is removed; coverage follows every process a test starts and combines the two platforms (`pyproject.toml`, `[tool.coverage.run]` and `[tool.coverage.paths]`). No interface the modules share changed. | Claude (builder) |
| 2026-12-10 | Prompt 109, Phase 7 step 1, the animated visualizations (branch phase7/visualize): REQ-V02 and REQ-V03 reworded (Alex, 2026-12-10), the identifiers kept: one size channel in the air with the smallest and largest classes compared by their deposited share, and the configured and the searched layouts both overlaid. Section 3.2's rows for config, mesh, monitor, placement, scenarios, solver_transport and io_manager name `scripts/visual_frames.py`, the renderer's data side, which reads run files through them; `scripts/visualize.py` draws. No module under `src/` changed. |
| 2026-12-10 | Prompt 109b, round 1 of Phase 7 step 1: section 5's scope line names one size channel in the air and the sizes compared by deposition (REQ-V02), as review 109 asked. `scripts/visual_frames.py` now reads each flow state's stored face velocities (`RunFile.read_flow_state`, REQ-S13) for the tracers that show the moving air; the rows of section 3.2 already name that read. No module under `src/` changed. |
