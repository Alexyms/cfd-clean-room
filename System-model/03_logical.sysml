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
     * does not hold yet (visualisation, the compiled core and its CUDA port)
     * are allocated as their slices land (prompt 115); the foundation's
     * landed with prompt 116, the flow solve's with prompt 117,
     * operating the room's (the scenario manager, placement, the march's
     * records and the device's lock) with prompt 118, and the last, the
     * compiled core, its CUDA port, their backend and the scripts that run a
     * scenario, run and convert the release batch and draw the frames, with
     * prompt 119.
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
         * what share of simulated releases a layout detects, where a detected
         * release could have come from, and how long until the whole room is
         * clean again, each answer with its assumptions and limits stated.
         */
        doc rationale /*
         * Until 2026-12-28 this read "what share of likely releases": no release spot is likelier
         * than another unless the user weights the regions (Alex, 2026-12-28).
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
         * The system as its functions. Each link is a dependency from the
         * function that receives to the function that provides, and says what
         * flows, so the functions read as data flow (migration slice 1, prompt
         * 116); the data contracts are the interfaces of CFD_Interfaces between
         * the physical parts allocated to them.
         */

        part defineTheRoom : DefineTheRoom;
        part representTheRoomOnAGrid : RepresentTheRoomOnAGrid;
        part solveTheAirflow : SolveTheAirflow;
        part carryTheParticles : CarryTheParticles;
        part runAScenario : RunAScenario;
        part watchTheSensors : WatchTheSensors;
        part supportDecisions : SupportDecisions;
        part recordAndPresent : RecordAndPresent;

        dependency gridFromRoom from representTheRoomOnAGrid to defineTheRoom {
            doc /* the room's extent, obstacles and grid settings */
        }
        dependency airflowFromRoom from solveTheAirflow to defineTheRoom {
            doc /* supply, returns, obstacles, fluid properties, solver settings */
        }
        dependency airflowFromGrid from solveTheAirflow to representTheRoomOnAGrid {
            doc /* cells, faces, layout, cell classification */
        }
        dependency airflowFromScenario from solveTheAirflow to runAScenario {
            doc /* the boundary state each interval needs */
        }
        dependency particlesFromRoom from carryTheParticles to defineTheRoom {
            doc /* sizes, particle and surface properties, inlet concentrations */
        }
        dependency particlesFromGrid from carryTheParticles to representTheRoomOnAGrid {
            doc /* cells, faces, layout */
        }
        dependency particlesFromAirflow from carryTheParticles to solveTheAirflow {
            doc /* face velocities and eddy viscosity */
        }
        dependency particlesFromScenario from carryTheParticles to runAScenario {
            doc /* sources and the intervals' timing */
        }
        dependency scenarioFromRoom from runAScenario to defineTheRoom {
            doc /* events and the timeline */
        }
        dependency sensorsFromRoom from watchTheSensors to defineTheRoom {
            doc /* sensor positions, channels, class limits */
        }
        dependency sensorsFromParticles from watchTheSensors to carryTheParticles {
            doc /* the concentration fields, read only */
        }
        dependency recordsFromAirflow from recordAndPresent to solveTheAirflow {
            doc /* flow states and their convergence */
        }
        dependency recordsFromParticles from recordAndPresent to carryTheParticles {
            doc /* frames and budgets */
        }
        dependency recordsFromSensors from recordAndPresent to watchTheSensors {
            doc /* readings and alerts */
        }
        dependency decisionsFromRecords from supportDecisions to recordAndPresent {
            doc /* release records */
        }
        dependency decisionsFromRoom from supportDecisions to defineTheRoom {
            doc /* mountable surfaces, class limits */
        }
    }

    part tool : CleanRoomTool {
        doc /* The functional instance the capabilities are satisfied by. */
    }

    /* --- The physical parts the model holds, allocated to their functions --- */

    allocate CFD_Architecture::sim.config to tool.defineTheRoom;
    allocate CFD_Architecture::sim.constants to tool.defineTheRoom;
    allocate CFD_Architecture::sim.boundary_registry to tool.defineTheRoom;
    allocate CFD_Architecture::sim.scenarios to tool.defineTheRoom;
    allocate CFD_Architecture::sim.scenarios to tool.runAScenario;
    allocate CFD_Architecture::sim.mesh to tool.representTheRoomOnAGrid;
    allocate CFD_Architecture::sim.staggered to tool.representTheRoomOnAGrid;
    allocate CFD_Architecture::sim.solver_staggered to tool.solveTheAirflow;
    allocate CFD_Architecture::sim.boundary_staggered to tool.solveTheAirflow;
    allocate CFD_Architecture::sim.boundary_vents to tool.solveTheAirflow;
    allocate CFD_Architecture::sim.momentum to tool.solveTheAirflow;
    allocate CFD_Architecture::sim.pressure to tool.solveTheAirflow;
    allocate CFD_Architecture::sim.multigrid to tool.solveTheAirflow;
    allocate CFD_Architecture::sim.stopping to tool.solveTheAirflow;
    allocate CFD_Architecture::sim.turbulence to tool.solveTheAirflow;
    allocate CFD_Architecture::sim.forces to tool.solveTheAirflow;
    allocate CFD_Architecture::sim.scalar_scheme to tool.solveTheAirflow;
    allocate CFD_Architecture::sim.particles to tool.carryTheParticles;
    allocate CFD_Architecture::sim.boundary_concentration to tool.carryTheParticles;
    allocate CFD_Architecture::sim.scalar_scheme to tool.carryTheParticles;
    allocate CFD_Architecture::sim.solver_transport to tool.carryTheParticles;
    allocate CFD_Architecture::sim.time_integration to tool.runAScenario;
    allocate CFD_Architecture::sim.device_lock to tool.runAScenario;
    allocate CFD_Architecture::sim.monitor to tool.watchTheSensors;
    allocate CFD_Architecture::sim.io_manager to tool.recordAndPresent;
    allocate CFD_Architecture::sim.march_records to tool.recordAndPresent;
    allocate CFD_Architecture::sim.release_batch to tool.supportDecisions;
    allocate CFD_Architecture::sim.decision_reference to tool.supportDecisions;
    allocate CFD_Architecture::sim.decision_page to tool.supportDecisions;
    allocate CFD_Architecture::sim.quick_estimate to tool.supportDecisions;
    allocate CFD_Architecture::sim.placement to tool.supportDecisions;

    /* --- Migration slice 4 (prompt 119): the compiled core and the product scripts --- */

    allocate CFD_Architecture::sim.cpu_core to tool.solveTheAirflow;
    allocate CFD_Architecture::sim.cpu_core to tool.carryTheParticles;
    allocate CFD_Architecture::sim.cpu_core to tool.runAScenario;
    allocate CFD_Architecture::sim.device_core to tool.solveTheAirflow;
    allocate CFD_Architecture::sim.device_core to tool.carryTheParticles;
    allocate CFD_Architecture::sim.device_core to tool.runAScenario;
    allocate CFD_Architecture::sim.core_backend to tool.solveTheAirflow;
    allocate CFD_Architecture::sim.core_backend to tool.carryTheParticles;
    allocate CFD_Architecture::sim.core_backend to tool.runAScenario;
    allocate CFD_Architecture::sim.run_scenario to tool.runAScenario;
    allocate CFD_Architecture::sim.release_batch_runner to tool.supportDecisions;
    allocate CFD_Architecture::sim.page_data to tool.supportDecisions;
    allocate CFD_Architecture::sim.site_figures to tool.supportDecisions;
    allocate CFD_Architecture::sim.site_data to tool.supportDecisions;
    allocate CFD_Architecture::sim.room_states to tool.supportDecisions;
    allocate CFD_Architecture::sim.visual_frames to tool.recordAndPresent;
    allocate CFD_Architecture::sim.visualize to tool.recordAndPresent;
}
