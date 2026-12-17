package CFD_Logical {
    doc /*
     * The logical layer: what the system does, independent of the code that
     * does it (two-layer model, Alex 2026-12-15). Capabilities, the
     * requirements that say what the system must achieve, are satisfied here;
     * design constraints, the requirements that say how this implementation
     * achieves it, stay on the physical parts of CFD_Architecture. The
     * physical parts are allocated to these functions below. When 3D replaces
     * a solver, a new physical part is allocated to the same function and the
     * function's requirements and verification do not move.
     *
     * Authored by the strategy chat, 2026-12-16. The physical parts the model
     * does not hold yet (the flow solve's modules, placement, visualisation,
     * the compiled core and its CUDA port) are allocated as their slices land
     * (prompt 115); the foundation's landed with prompt 116.
     */

    private import CFD_Architecture::*;

    part def DefineTheRoom {
        doc /*
         * Holds everything that describes a room and a run: the geometry, the
         * supply, returns and openings, the obstacles, the cleanliness class,
         * the particle sizes, the scenario's events and every numerical
         * setting, from one source, validated when it is read. Gives every
         * other function the parameters it needs and holds no state of a run.
         */
    }

    part def RepresentTheRoomOnAGrid {
        doc /*
         * Turns the room into the cells and faces the solvers work on, and
         * classifies each cell as air or solid. Holds no field values.
         */
    }

    part def SolveTheAirflow {
        doc /*
         * Finds the room's airflow for each state the scenario needs: the face
         * velocities, and with the turbulence model the eddy viscosity, that
         * conserve mass at every cell. States the regime it solved (a steady
         * mean, or time-resolved) and refuses to hand on a state that did not
         * meet its stopping rule.
         */
    }

    part def CarryTheParticles {
        doc /*
         * Moves every particle size class through a given airflow: advection,
         * turbulent and Brownian diffusion, settling, deposition on surfaces,
         * and sources, conserving particles with a budget per class, never
         * negative, at a stable step.
         */
    }

    part def RunAScenario {
        doc /*
         * Coordinates a run: the timeline of events, the airflow state each
         * interval uses, the hand-over between intervals, checkpoints and
         * restarts, and the order in which particles move, sensors read and
         * records are written each step.
         */
    }

    part def WatchTheSensors {
        doc /*
         * Reads each sensor's channels from the concentration fields without
         * changing them, raises and clears alerts against the class limits,
         * and reports detection latency.
         */
    }

    part def SupportDecisions {
        doc /*
         * Answers the questions a director acts on: where sensors should go,
         * what share of likely releases a layout detects, where a detected
         * release could have come from, and how long until the whole room is
         * clean again, each answer with its assumptions and limits stated.
         */
    }

    part def RecordAndPresent {
        doc /*
         * Keeps what a run produced, in files whose contents are checked, and
         * turns records into what a reader sees: frames, budgets, readings,
         * convergence histories, videos, plots and the decision page's data.
         * Every number shown comes from a record.
         */
    }

    part def CleanRoomTool {
        doc /*
         * The system as its functions. The connections say what each function
         * needs from another; their data contracts are the interfaces of
         * CFD_Interfaces between the physical parts allocated to them.
         */

        part defineTheRoom : DefineTheRoom;
        part representTheRoomOnAGrid : RepresentTheRoomOnAGrid;
        part solveTheAirflow : SolveTheAirflow;
        part carryTheParticles : CarryTheParticles;
        part runAScenario : RunAScenario;
        part watchTheSensors : WatchTheSensors;
        part supportDecisions : SupportDecisions;
        part recordAndPresent : RecordAndPresent;

        connect defineTheRoom to representTheRoomOnAGrid;
        connect defineTheRoom to solveTheAirflow;
        connect defineTheRoom to carryTheParticles;
        connect defineTheRoom to runAScenario;
        connect defineTheRoom to watchTheSensors;
        connect representTheRoomOnAGrid to solveTheAirflow;
        connect representTheRoomOnAGrid to carryTheParticles;
        connect solveTheAirflow to carryTheParticles;
        connect runAScenario to solveTheAirflow;
        connect runAScenario to carryTheParticles;
        connect runAScenario to watchTheSensors;
        connect carryTheParticles to watchTheSensors;
        connect runAScenario to recordAndPresent;
        connect recordAndPresent to supportDecisions;
    }

    part tool : CleanRoomTool {
        doc /* The functional instance the capabilities are satisfied by. */
    }

    /* --- The physical parts the model holds, allocated to their functions --- */

    allocate CFD_Architecture::sim.config to tool.defineTheRoom;
    allocate CFD_Architecture::sim.constants to tool.defineTheRoom;
    allocate CFD_Architecture::sim.boundary_registry to tool.defineTheRoom;
    allocate CFD_Architecture::sim.scenarios to tool.defineTheRoom;
    allocate CFD_Architecture::sim.mesh to tool.representTheRoomOnAGrid;
    allocate CFD_Architecture::sim.staggered to tool.representTheRoomOnAGrid;
    allocate CFD_Architecture::sim.solver_staggered to tool.solveTheAirflow;
    allocate CFD_Architecture::sim.particles to tool.carryTheParticles;
    allocate CFD_Architecture::sim.boundary_concentration to tool.carryTheParticles;
    allocate CFD_Architecture::sim.scalar_scheme to tool.carryTheParticles;
    allocate CFD_Architecture::sim.solver_transport to tool.carryTheParticles;
    allocate CFD_Architecture::sim.time_integration to tool.runAScenario;
    allocate CFD_Architecture::sim.monitor to tool.watchTheSensors;
    allocate CFD_Architecture::sim.io_manager to tool.recordAndPresent;
    allocate CFD_Architecture::sim.release_batch to tool.supportDecisions;
    allocate CFD_Architecture::sim.decision_reference to tool.supportDecisions;
    allocate CFD_Architecture::sim.decision_page to tool.supportDecisions;
}
