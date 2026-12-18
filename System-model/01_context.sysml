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
     * rule, the turbulence model and the obstacle forces, prompt 117), and
     * migration slice 3, operating the room (the scenario manager, sensor
     * placement, the march's records and the device's lock, prompt 118).
     * Every part the architecture names is modelled.
     *
     * The modules listed as pending have no part yet. The list shrinks slice
     * by slice (the compiled core's backend is the last, slice 4's) and the
     * structure check fails on a module that is neither allocated to a part
     * nor listed here.
     */

    private import ScalarValues::*;
    private import CFD_Types::*;

    @PendingModules {
        modules = "src/core_backend.py";
    }
}
