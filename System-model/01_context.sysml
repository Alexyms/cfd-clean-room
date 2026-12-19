package CFD_Context {
    doc /*
     * What the system is, where its boundary lies and who uses it (migration
     * slice 4, prompt 119, from docs/SYSTEM.md sections 1 and 5, archived as
     * docs/archive/SYSTEM_2026-12-18.md).
     *
     * A from-scratch Computational Fluid Dynamics engine simulating clean
     * room airflow and contamination transport. The system solves
     * incompressible Navier-Stokes equations for a 2D velocity field using the
     * Finite Volume method, then solves advection-diffusion equations for
     * particle concentration across five size classes on top of that velocity
     * field. An alert monitoring layer tracks contamination against ISO 14644
     * thresholds for reactive detection and proactive sensor placement
     * analysis.
     *
     * The simulation domain is a vertical cross-section of a semiconductor
     * clean room with HEPA supply vents, return vents, an entry door, process
     * equipment, and a laminar flow hood.
     *
     * The product's purpose is comparative (a stakeholder need, recorded by
     * Alex on 2026-10-09, prompt 45): the tool says where particles accumulate
     * in the room and how a change of layout moves that. It does not defend
     * absolute particle counts. Its product validation (VAL-018, ECR-002 step
     * 8) asks for the deposition hotspots and the ranking of layouts to be
     * stable under grid refinement, under the two k-epsilon variants, and
     * across the turbulent Schmidt number's literature range (0.2 to 1.3).
     * Amended 2026-10-15 (Alex, prompt 56): the variant clause is closed, the
     * product running the standard variant with VAL-020's caveat (turbulence
     * over the equipment tops about 30% high, inflating turbulent mixing and
     * absolute deposition there by a similar factor in every layout), so
     * VAL-018 asks for the hotspots and the ranking of layouts to be stable
     * under grid refinement (160x60 against 320x120) and across the turbulent
     * Schmidt number's range (0.2 to 1.3).
     *
     * Amended 2026-10-15 (Alex, prompt 58, before the Phase 3 gate): the
     * comparative claim is stated per metric, not by one combined score. Step
     * 8's single score (process-top deposition) ranked the deliberately poor
     * layout best because it sweeps the litho-top emission across the room
     * past the hood entry; the tool's job is a robust ranking on whatever the
     * designer cares about, and a combined score defined now would be fitted
     * to the result. The Phase 3 gate report
     * (docs/reports/phase3_transport_report.md) states the claim per metric,
     * ties included. Stated limit of the same date: VAL-021 is closed as a
     * documented gap, since no published measurement fits a 2D slice
     * (docs/reports/ecr002_val021_feasibility.md), so the transport's
     * turbulent spreading is unvalidated against measurement until a 3D model
     * (Phase 6) can be compared with one.
     *
     * Its users are the people who design or run a cleanroom and decide where
     * its sensors go, where a release came from, how long the room takes to
     * be clean again and how a change of layout moves where contamination
     * goes (docs/CHARTER.md, section 1). They reach the system through the
     * scenario runner, the decision page and the renderer's stills and
     * videos.
     *
     * The system's boundary: every part of CFD_Architecture::sim is inside
     * it, the modules under src/, the compiled core under core/, the scripts
     * that run a scenario, run and convert the release batch and draw the
     * frames, and the decision page's arithmetic. The documents named
     * inScope, outOfScope and tooling below say what lies inside the scope
     * and what lies outside the boundary on purpose.
     */

    doc inScope /*
     * In scope (v1), from docs/SYSTEM.md section 5:
     * - 2D vertical cross-section domain
     * - Incompressible Navier-Stokes (SIMPLE algorithm), laminar or with the
     *   k-epsilon turbulence model (ADR-012)
     * - Finite Volume on structured rectangular grid
     * - Staircase representation of internal obstacles
     * - Five-class Eulerian particle transport with settling and diffusion
     * - Cunningham slip correction for sub-micron particles
     * - Four contamination scenarios: door seal leak, HEPA filter breach,
     *   equipment dust release, and the clean-out (recovery), added 2026-10-16
     *   (Alex's decision 3 of that date, ADR-014; recorded under the scope
     *   change process with PROJECT_PLAN's Phase 4 rows)
     * - Alert monitoring with configurable sensors and ISO 14644 thresholds
     * - Sensor placement comparison across scenarios
     * - Animated visualizations, one size channel in the air and the sizes
     *   compared by deposition (REQ-V02)
     * - Hybrid Python/C++ (and CUDA) implementation (NumPy reference solver for
     *   validation, a compiled core for production; ADR-017)
     * - Centralized YAML configuration
     * - Phase-gated development with validation tests before code
     */

    doc outOfScope /*
     * Out of scope (v1), from docs/SYSTEM.md section 5:
     * - 3D simulation (the core is written per direction, ADR-017 decision 4;
     *   the 3D model is Phase 8, opened by an ECR after Phase 7)
     * - LES, DNS, and RANS models other than k-epsilon
     * - Thermal buoyancy / hot equipment convection
     * - Ionizer / electrostatic precipitation (extension point preserved per
     *   ADR-007)
     * - Unstructured meshes
     * - Multi-room or multi-bay simulation
     * - Real-time sensor hardware integration
     * - GPU acceleration beyond the single-GPU CUDA port of the core (e.g.,
     *   multi-GPU, tensor core exploitation; ADR-017)
     * - Particle-particle interactions, coagulation, electrostatic effects
     * - Thermophoresis
     *
     * A change of scope is Alex's decision (docs/CHARTER.md, section 5).
     */

    doc tooling /*
     * Verification and build tooling, outside the system's boundary on
     * purpose (migration slice 4's design, section 2): it checks, measures or
     * builds the system and is not part of what the system does, so it has no
     * part and its imports of the system's modules are not connections.
     * scripts/benchmark.py, scripts/compare_runs.py, scripts/preflight.py,
     * scripts/self_convergence.py, scripts/stopping_probe.py,
     * scripts/val001_order.py, scripts/view_field.py,
     * scripts/blas_thread_probe.py, scripts/gen_system_map.py,
     * scripts/sysml_tool.py and its wrappers (scripts/sysml.ps1,
     * scripts/sysml_wsl.sh), and the setup and build scripts
     * (scripts/setup_linux_env.sh, scripts/setup_sysml.sh,
     * scripts/build_core.sh).
     */

    private import ScalarValues::*;
    private import CFD_Types::*;
}
