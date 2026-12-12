package CFD_Context {
    doc /*
     * What surrounds the slices of the model that have landed (ADR-019 G).
     *
     * The pilot slice is the transport march (ADR-019 F). Four parts outside
     * it are named in the architecture because the slice's items come from
     * them or go to them (the configuration, the mesh, the flow solver and the
     * scenario manager): each is tied to its module, carries the one port the
     * slice meets it through, and is not modelled inside. Its own contracts,
     * requirements and verification arrive with its slice, and until then
     * docs/SYSTEM.md holds them.
     *
     * The modules listed as pending have no part yet. The list shrinks slice
     * by slice (the flow solver, the boundaries, the scenarios, the alert
     * monitor and placement, the compiled core and its device, configuration)
     * and the structure check fails on a module that is neither allocated to
     * a part nor listed here.
     */

    private import ScalarValues::*;
    private import CFD_Types::*;

    @PendingModules {
        modules = (
            "src/boundary_registry.py",
            "src/boundary_staggered.py",
            "src/boundary_vents.py",
            "src/constants.py",
            "src/core_backend.py",
            "src/decision_reference.py",
            "src/device_lock.py",
            "src/forces.py",
            "src/march_records.py",
            "src/momentum.py",
            "src/multigrid.py",
            "src/placement.py",
            "src/pressure.py",
            "src/release_batch.py",
            "src/staggered.py",
            "src/stopping.py",
            "src/turbulence.py"
        );
    }
}
