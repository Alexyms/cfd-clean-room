package CFD_Context {
    doc /*
     * What surrounds the slices of the model that have landed (ADR-019 G).
     *
     * The pilot slice is the transport march (ADR-019 F); the decision tools
     * followed (prompt 112), migration slice 1, the foundation (the
     * configuration, the physical constants, the boundary registry, the mesh
     * and the staggered layout, prompt 116), and migration slice 2, the flow
     * solve (the velocity boundary, the vents, the momentum predictor, the
     * pressure correction and its multigrid, the outer loop, the stopping
     * rule, the turbulence model and the obstacle forces, prompt 117). One
     * part outside them is named in the architecture because the slices'
     * items come from it or go to it (the scenario manager): it is tied to
     * its module, carries the ports the slices meet it through, and is not
     * modelled inside. Its own contracts, requirements and verification
     * arrive with its slice, and until then docs/SYSTEM.md holds them.
     *
     * The modules listed as pending have no part yet. The list shrinks slice
     * by slice (the scenarios, the alert monitor and placement, the compiled
     * core and its device) and the structure check fails on a module that is
     * neither allocated to a part nor listed here.
     */

    private import ScalarValues::*;
    private import CFD_Types::*;

    @PendingModules {
        modules = (
            "src/core_backend.py",
            "src/device_lock.py",
            "src/march_records.py",
            "src/placement.py"
        );
    }
}
