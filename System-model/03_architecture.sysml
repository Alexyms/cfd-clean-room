package CFD_Architecture {
    doc /*
     * The parts of the system and how they are connected (ADR-019 B). Each
     * part is one module under src/. A connection is an interface, a data
     * contract between a provider's port and a consumer's, or, where one
     * module uses another and no item of this slice flows between them, a
     * dependency that says what the use is and which slice will give it a
     * contract.
     *
     * The pilot slice (ADR-019 F): the transport solver, the scalar scheme,
     * the concentration boundary, the particle physics, the march, the alert
     * monitor and the run file. The foundation (migration slice 1, prompt
     * 116): the configuration, the physical constants, the boundary
     * registry, the mesh and the staggered layout, which every other part
     * reads before any field exists. The flow solve (migration slice 2,
     * prompt 117): the velocity boundary, the vents, the momentum
     * predictor, the pressure correction and its multigrid preconditioner,
     * the outer loop, the stopping rule, the turbulence model and the
     * obstacle forces. Operating the room (migration slice 3, prompt 118):
     * the scenario manager, sensor placement, the march's records and the
     * device's lock. No behaviour is modelled.
     */

    private import ScalarValues::*;
    private import CFD_Types::*;
    private import CFD_Interfaces::*;

    /* --- The pilot slice --- */

    part def ParticlePhysics {
        doc /*
         * Computes each size class's transport properties from the configured
         * sizes and fluid properties: the Cunningham correction, the settling
         * velocity, the Brownian diffusion coefficient, the deposition velocity
         * by surface and the HEPA collection efficiency.
         */
        @ModuleAllocation {
            module = "src/particles.py";
            role = ModuleRole::modelled;
        }
        port configIn : ~ConfigurationPort;
        port constantsIn : ~ConstantsPort;
        port propertiesOut : ParticlePropertiesPort;
    }

    part def ConcentrationBoundary {
        doc /*
         * Derives each class's scalar condition on every staggered face from
         * the configured boundary segments and the particle properties, as
         * read-only data for the transport solver. It reads no concentration
         * field and writes none.
         *
         * Each face's condition is the concentration an inlet carries, the
         * deposition velocity and surface code at every wall and obstacle face,
         * and whether the face carries the settling increment, derived from the
         * registry's shared coverage and the particle physics.
         */
        @ModuleAllocation {
            module = "src/boundary_concentration.py";
            role = ModuleRole::modelled;
        }
        port configIn : ~ConfigurationPort;
        port gridIn : ~GridPort;
        port layoutIn : ~LayoutPort;
        port coverageIn : ~CoveragePort;
        port ventsIn : ~VelocityConditionsPort;
        port propertiesIn : ~ParticlePropertiesPort;
        port flowIn : ~FlowStatePort;
        port conditionsOut : ConcentrationConditionsPort;
    }

    part def ScalarScheme {
        doc /*
         * The cell-centred scalar scheme the transport solver and the
         * turbulence model share: QUICK's face value bounded by the UMIST
         * limiter, the advective flux along one axis, and the backward Euler
         * solve of diffusion with a non-negative sink.
         *
         * The flux takes the inflow value or the upwind cell at a domain face;
         * the diffusion solve is Jacobi or, for k and eps,
         * diagonal-preconditioned conjugate gradients that fall back to Jacobi
         * on the cap or a non-positive value, on per-face conductances with one
         * step or a step per cell, with an optional mask of cells held at their
         * value.
         */
        @ModuleAllocation {
            module = "src/scalar_scheme.py";
            role = ModuleRole::modelled;
        }
        port gridIn : ~GridPort;
        port scheme : ScalarSchemePort;
    }

    part def TransportSolver {
        doc /*
         * Advances one particle class one explicit step on the staggered face
         * velocities: bounded advection under forward Euler, implicit
         * diffusion and deposition, settling on the faces marked for it,
         * sources added and booked, and one budget per class.
         *
         * Advection is QUICK's face value bounded by the UMIST limiter at a
         * Courant number the configuration sets; diffusion and deposition are
         * solved by Jacobi on per-face conductances, the Brownian coefficient
         * plus nu_t / Sc_t on interior faces when it is handed an eddy
         * viscosity field; SOLID cells stay zero; and it defines FieldHistory,
         * the output contract for the animation.
         */
        @ModuleAllocation {
            module = "src/solver_transport.py";
            role = ModuleRole::modelled;
        }
        port configIn : ~ConfigurationPort;
        port gridIn : ~GridPort;
        port layoutIn : ~LayoutPort;
        port propertiesIn : ~ParticlePropertiesPort;
        port conditionsIn : ~ConcentrationConditionsPort;
        port schemeClient : ~ScalarSchemePort;
        port step : TransportStepPort;
        port budgetOut : BudgetPort;
    }

    part def March {
        doc /*
         * The transport march of a scenario's run (tier 1 of
         * src/time_integration.py): every class at one step through the
         * intervals, the fields and budgets carried across each switch, and
         * the frames, readings and checkpoints written through the run file.
         * It discretises nothing. Each interval's flow state is solved once,
         * warm-started from the state before it, or kept from another run
         * file, on the scenario manager's intervals; under tier 2 the march
         * runs the flow itself through the flow solver's time-accurate solve
         * and writes its frames, per-step counts and forces through the run
         * file (operating the room, prompt 118).
         *
         * Each interval is divided into equal steps under the stable step; the
         * run writes each step's sweep counts and the alert monitor's table,
         * continues from its checkpoint, keeps the arrival maps of every run
         * every step and a clean-out's recovery outputs, and gives each
         * sensor's latency per contaminating event from the monitor and from
         * the maps. Under solver.backend core or cuda it composes the core's
         * backend's march into its own run and builds each steady solver
         * through the backend's factory; under tier 2 it writes the lift and
         * drag and two-level checkpoints, restarts bitwise and reads the
         * Strouhal number and the drag coefficient at the end.
         */
        @ModuleAllocation {
            module = "src/time_integration.py";
            role = ModuleRole::modelled;
        }
        port configIn : ~ConfigurationPort;
        port gridIn : ~GridPort;
        port layoutIn : ~LayoutPort;
        port flowIn : ~FlowStatePort;
        port planIn : ~IntervalPlanPort;
        port stepClient : ~TransportStepPort;
        port fieldsOut : ObservedFieldsPort;
        port sensorIn : ~SensorRecordPort;
        port recordsOut : TransportRecordsPort;
        port forcesIn : ~ObstacleForcePort;
    }

    part def AlertMonitor {
        doc /*
         * Reads each sensor's cell of every class field after every step and
         * keeps the alerts and the arrival maps. It reads the fields and never
         * writes them (REQ-A06). Its alert and latency rules are REQ-A01 to
         * REQ-A04's (operating the room, prompt 118).
         *
         * It reads a sensor's cell by ADR-014 C's cell rule and sums the
         * counter's channels, each class and every larger one (ISO 14644-1's
         * cumulative counts); opens an alert at the first channel reading at or
         * above its threshold and closes it at the first below, keeping each
         * alert's times, opening reading and peak; gives each sensor's latency
         * from each event onset; keeps the arrival maps, per contaminating
         * event, channel and non-SOLID cell the first step time at or after the
         * onset at or above the threshold, by the same rule; and carries both
         * states for the checkpoint.
         */
        @ModuleAllocation {
            module = "src/monitor.py";
            role = ModuleRole::modelled;
        }
        port configIn : ~ConfigurationPort;
        port gridIn : ~GridPort;
        port fieldsIn : ~ObservedFieldsPort;
        port recordOut : SensorRecordPort;
        port arrivalOut : ArrivalRecordPort;
    }

    part def RunFile {
        doc /*
         * Writes a run's HDF5 run file by appending and its checkpoint file by
         * atomic replacement, and reads each back bit for bit. The pilot holds
         * its transport datasets; the flow slice (prompt 117) its flow states,
         * each with its convergence record; operating the room (prompt 118)
         * the transient group, tier 2's frames, per-step series and checkpoint.
         *
         * The run file holds the merged configuration with its restart hash,
         * the flow states, the transport frames, budgets, sensor readings, the
         * implicit solve's sweep counts per step and class, the alert table, a
         * clean-out's recovery outputs and the arrival maps; the checkpoint
         * file holds the march's checkpoint and the steady solve's. It refuses
         * a restart under a changed configuration, so a killed or capped run
         * continues to what the uninterrupted run reaches.
         */
        @ModuleAllocation {
            module = "src/io_manager.py";
            role = ModuleRole::modelled;
        }
        port recordsIn : ~TransportRecordsPort;
        port budgetIn : ~BudgetPort;
        port arrivalIn : ~ArrivalRecordPort;
        port flowIn : ~FlowStatePort;
    }

    /* --- The foundation (migration slice 1, prompt 116) --- */

    part def ConfigurationLoader {
        doc /*
         * Loads a run's YAML configuration, a scenario's merged over its base,
         * into typed read-only records, and refuses at load time any key that
         * is missing, unknown, of the wrong type, not finite or out of range,
         * naming it (REQ-C01 to REQ-C03). Every other part takes its parameters
         * from it and defines none; it solves, meshes and writes nothing.
         */
        @ModuleAllocation {
            module = "src/config.py";
            role = ModuleRole::modelled;
        }
        port configOut : ConfigurationPort;
    }

    part def PhysicalConstants {
        doc /*
         * Holds the physical constants every part shares, gravity and the
         * Boltzmann constant, each once and in SI units (REQ-C04). No other
         * module defines its own copy, and it reads nothing.
         */
        @ModuleAllocation {
            module = "src/constants.py";
            role = ModuleRole::modelled;
        }
        port constantsOut : ConstantsPort;
    }

    part def BoundaryRegistry {
        doc /*
         * Interprets the configured boundary segments once for every boundary
         * layer: which segment covers a point of a domain edge or an obstacle
         * face, its type, and the velocity it prescribes there (REQ-S12.1). It
         * reads the configuration and the edge-cell inputs it is handed, and
         * never a mesh or a field.
         *
         * SOLID cells read as walls.
         */
        @ModuleAllocation {
            module = "src/boundary_registry.py";
            role = ModuleRole::modelled;
        }
        port configIn : ~ConfigurationPort;
        port coverageOut : CoveragePort;
    }

    part def MeshBuilder {
        doc /*
         * Builds the structured grid from the configured room, uniform or
         * stretched per axis (REQ-S11), and classifies each cell as FLUID,
         * SOLID or BOUNDARY by the one obstacle rule. It holds no field value
         * and imposes no boundary condition.
         *
         * A stretched axis is geometrically clustered at the walls or between
         * interior breakpoints the loader derives, and the grid gives the face,
         * centre, width and centre-to-centre arrays a face-based stencil needs.
         */
        @ModuleAllocation {
            module = "src/mesh.py";
            role = ModuleRole::modelled;
        }
        port configIn : ~ConfigurationPort;
        port gridOut : GridPort;
    }

    part def FieldLayout {
        doc /*
         * Fixes where the fields sit on the grid, the staggered (MAC)
         * arrangement (REQ-S07): the face and centre shapes, their allocation,
         * the face-to-centre average, the face velocities' read-only type, and
         * the cells behind each domain edge's and obstacle face's faces, which
         * every boundary layer reads. It holds no discretisation: no flux,
         * gradient or coefficient.
         */
        @ModuleAllocation {
            module = "src/staggered.py";
            role = ModuleRole::modelled;
        }
        port configIn : ~ConfigurationPort;
        port gridIn : ~GridPort;
        port layoutOut : LayoutPort;
    }

    /* --- The flow solve (migration slice 2, prompt 117) --- */

    part def VelocityBoundary {
        doc /*
         * Imposes the velocity boundary conditions directly on the staggered
         * faces (REQ-S12): it writes the normal components on the domain-edge
         * faces and every vent face, and hands the tangential and
         * pressure-outlet data, which have no storage location on the wall,
         * to the parts that read them. Which segment covers each face is the
         * registry's coverage; it writes nothing outside the domain and
         * nothing to the pressure.
         *
         * What it hands on is the tangential wall values and wall distances,
         * the pressure outlets and the wall faces, for the momentum and
         * pressure steps and the wall functions.
         */
        @ModuleAllocation {
            module = "src/boundary_staggered.py";
            role = ModuleRole::modelled;
        }
        port configIn : ~ConfigurationPort;
        port gridIn : ~GridPort;
        port layoutIn : ~LayoutPort;
        port coverageIn : ~CoveragePort;
        port ventsIn : ~VelocityConditionsPort;
        port conditionsOut : VelocityConditionsPort;
    }

    part def VentBoundary {
        doc /*
         * Derives the equipment vents' faces once (ADR-014 J): which faces of
         * an obstacle face each vent covers, its condition and its stored
         * normal velocity, for the velocity, turbulence and concentration
         * layers alike. It reads the mesh and the registry and no field, and
         * refuses a vent that covers no face or a recirculating pair whose
         * flows differ on the faces.
         *
         * The faces come from the staggered layout's obstacle-face inputs and
         * the registry's first-match coverage, with the face masks the three
         * layers read.
         */
        @ModuleAllocation {
            module = "src/boundary_vents.py";
            role = ModuleRole::modelled;
        }
        port configIn : ~ConfigurationPort;
        port gridIn : ~GridPort;
        port layoutIn : ~LayoutPort;
        port coverageIn : ~CoveragePort;
        port conditionsOut : VelocityConditionsPort;
    }

    part def MomentumPredictor {
        doc /*
         * Predicts the face velocities of one outer iteration (REQ-S09): the
         * upwind implicit matrix with QUICK's correction as a deferred source,
         * under-relaxed Jacobi sweeps, an optional effective viscosity, the
         * wall functions' wall viscosity and, for a time-accurate step, the
         * time derivative. It reads the boundary entries as given and never
         * writes them, and corrects no pressure.
         *
         * With an effective viscosity it adds the face rule's stress source;
         * obstacle faces take the domain edge's wall stencil; the time
         * derivative is implicit Euler or BDF2 at the unknown faces; and it
         * returns the diagonal coefficients the pressure correction needs.
         */
        @ModuleAllocation {
            module = "src/momentum.py";
            role = ModuleRole::modelled;
        }
        port configIn : ~ConfigurationPort;
        port gridIn : ~GridPort;
        port layoutIn : ~LayoutPort;
        port conditionsIn : ~VelocityConditionsPort;
    }

    part def PressureCorrection {
        doc /*
         * Corrects a prediction so each cell conserves mass (REQ-S04, REQ-S08):
         * the right-hand side is the divergence of the stored face velocities,
         * the solve conjugate gradients preconditioned by one multigrid
         * V-cycle, or its diagonal on request, from p' = 0 to a relative
         * residual, a rounding floor or a reported cap. Walls contribute no
         * coefficient; it predicts no momentum.
         *
         * It assembles the equation from the momentum diagonals, chooses the
         * preconditioner by the pressure_preconditioner key, and corrects the
         * face velocities and updates the pressure.
         */
        @ModuleAllocation {
            module = "src/pressure.py";
            role = ModuleRole::modelled;
        }
        port configIn : ~ConfigurationPort;
        port gridIn : ~GridPort;
        port layoutIn : ~LayoutPort;
        port conditionsIn : ~VelocityConditionsPort;
    }

    part def MultigridPreconditioner {
        doc /*
         * One V-cycle of additive-correction multigrid over the pressure
         * correction's five-point system, the conjugate gradients'
         * preconditioner: symmetric, positive on the range and zero at cells
         * with no equation. It knows the system it is handed and nothing else
         * of the solver.
         *
         * Its hierarchy is built by 2x2 aggregation, its coarse operators the
         * exact Galerkin sums with no probing; the V-cycle smooths by weighted
         * Jacobi and solves the coarsest level by a dense pseudo-inverse.
         */
        @ModuleAllocation {
            module = "src/multigrid.py";
            role = ModuleRole::modelled;
        }
    }

    part def FlowSolver {
        doc /*
         * Runs the outer loop (REQ-S05): steady SIMPLE, each outer iteration a
         * momentum prediction and a pressure correction and, with the
         * turbulence model, a step of k and eps, until the stopping rule
         * stops it or the cap; or a time-accurate march (REQ-N04). It hands
         * on a state with its convergence record and its faces on their
         * staggered storage locations (REQ-S13), and never a state its rule
         * did not stop. It discretises nothing itself.
         *
         * It returns cell-centred fields in the harness's callback shape; stops
         * by the velocity-step rule or, when configured, the error-estimate
         * rule; and marches a laminar flow state through implicit time steps,
         * BDF2 after an implicit Euler first step, each to a velocity-step
         * criterion with a cap that fails the run.
         */
        @ModuleAllocation {
            module = "src/solver_staggered.py";
            role = ModuleRole::modelled;
        }
        port configIn : ~ConfigurationPort;
        port gridIn : ~GridPort;
        port layoutIn : ~LayoutPort;
        port conditionsIn : ~VelocityConditionsPort;
        port turbulenceIn : ~TurbulenceStatePort;
        port flowOut : FlowStatePort;
    }

    part def StoppingRule {
        doc /*
         * Decides when a steady solve has converged (REQ-S01, REQ-S04 as
         * clarified): the error_estimate rule, the velocity step's estimated
         * iteration error with the cell and domain continuity conditions and,
         * with the turbulence model, the eddy viscosity's estimate; and the
         * snapshot each outer iteration reports. It has no solver dependency,
         * so it is tested on synthetic histories.
         *
         * Its conditions: (a) the iteration error estimated from the step and
         * its fitted geometric rate, over a physical velocity scale; (b) the
         * worst per-cell mass imbalance against its own tolerance; (c) the
         * summed imbalance over the through-flow, which shares (a)'s tolerance;
         * (d) the signed imbalance summed over the domain, which shares (b)'s;
         * and with the turbulence model (e), the same estimate on the eddy
         * viscosity over the molecular viscosity plus the median eddy viscosity
         * of the FLUID cells, which the solver passes each outer iteration. The
         * snapshot is IterationState.
         */
        @ModuleAllocation {
            module = "src/stopping.py";
            role = ModuleRole::modelled;
        }
    }

    part def TurbulenceModel {
        doc /*
         * Advances k and eps on a given face field (REQ-S14): advection by the
         * shared scalar scheme, explicit growth and one implicit solve per
         * quantity, nothing clipped, and the wall functions at walls and
         * obstacle faces (REQ-S17). It keeps k and eps positive or raises
         * (REQ-S15), and never moves the faces it is given.
         *
         * The model is standard or RNG, each variant's constants module data;
         * its boundary values come from a conditions object the caller builds
         * each step, and it gives the kinematic eddy viscosity; the scalable
         * wall functions build those conditions, the wall viscosity of the
         * momentum wall faces and the inlet values the coupled solve starts
         * from.
         */
        @ModuleAllocation {
            module = "src/turbulence.py";
            role = ModuleRole::modelled;
        }
        port configIn : ~ConfigurationPort;
        port gridIn : ~GridPort;
        port layoutIn : ~LayoutPort;
        port coverageIn : ~CoveragePort;
        port conditionsIn : ~VelocityConditionsPort;
        port ventsIn : ~VelocityConditionsPort;
        port schemeClient : ~ScalarSchemePort;
        port turbulenceOut : TurbulenceStatePort;
    }

    part def ObstacleForces {
        doc /*
         * Measures the drag and the lift on a named obstacle from a state's
         * pressure and shear, by the momentum predictor's own stencils, and
         * the Strouhal number of the lift (ADR-014 F). It reads the fields it
         * is given and writes none.
         *
         * It gives the drag and lift coefficients beside the forces, and reads
         * the Strouhal number from the lift's last ten periods' interpolated
         * zero crossings, with the spectrum's peak as the cross-check, refusing
         * fewer than ten.
         */
        @ModuleAllocation {
            module = "src/forces.py";
            role = ModuleRole::modelled;
        }
        port configIn : ~ConfigurationPort;
        port gridIn : ~GridPort;
        port forcesOut : ObstacleForcePort;
    }

    /* --- Operating the room (migration slice 3, prompt 118) --- */

    part def ScenarioManager {
        doc /*
         * Turns a loaded scenario into its timeline and the intervals between
         * event boundaries (ADR-014 A): an event's start and end are interval
         * boundaries, active from its start and expired at its end. Keys each
         * interval's flow state by a fingerprint of the segment keys the
         * velocity layer reads, so an event that changes only what the
         * transport reads never adds a state, and gives the source rate of
         * every class at a time, an interval's concentration boundary and the
         * initial fields on the mesh, zero in SOLID cells. It solves, marches
         * and writes nothing.
         */
        @ModuleAllocation {
            module = "src/scenarios.py";
            role = ModuleRole::modelled;
        }
        port configIn : ~ConfigurationPort;
        port gridIn : ~GridPort;
        port planOut : IntervalPlanPort;
    }

    part def SensorPlacement {
        doc /*
         * Scores sensor layouts over a set of scenario run files and searches
         * for the best (REQ-A05): reads each run's arrival maps, or rebuilds
         * them from its stored frames and says so; stacks the runs into units
         * of scenario, contaminating event and counter channel; scores any
         * layout under the worst-case, mean and coverage rules; states the
         * candidate cells from the configured surfaces, standoff and stand
         * band, away from every scored scenario's openings and source boxes;
         * searches and ranks; and reads each all-clear unit's clear times from
         * the stored frames (REQ-A07). It writes no run file and never
         * compares two countings.
         *
         * The search is exact for one and two sensors, and for the worst case
         * at any count by a set cover; for the all-clear role it gives a
         * layout's and the room's clear times and the premature interval
         * between them and adds all-clear sensors to a detection layout one at
         * a time; and it marks a latency that falls after an event's end has
         * changed the scenario's flow state.
         */
        @ModuleAllocation {
            module = "src/placement.py";
            role = ModuleRole::modelled;
        }
        port configIn : ~ConfigurationPort;
        port gridIn : ~GridPort;
        port layoutIn : ~LayoutPort;
        port coverageIn : ~CoveragePort;
        port placementOut : SensorPlacementPort;
    }

    part def MarchRecords {
        doc /*
         * Holds the records and constants the reference's march and the
         * core's share: an interval as the march steps it, what on_step is
         * handed after each step, the recovery challenge's 100:1 constants,
         * the copy of a budget list and the two methods the core asks of a
         * recovery tracker, so that the march and the core's backend need not
         * import each other. It computes nothing and writes nothing.
         */
        @ModuleAllocation {
            module = "src/march_records.py";
            role = ModuleRole::modelled;
        }
    }

    part def DeviceLock {
        doc /*
         * Holds the shared device's lock (prompt 107): an exclusive lock on a
         * file under the user's home that a cuda run takes before it opens the
         * device, the operating system's lock on the open file, so that it
         * ends with the last process holding the file open; a second run
         * waits for it and says so, and a child handed its parent's lock holds
         * it through the inherited file. It serves nothing and listens on
         * nothing, and the test suites take no lock.
         *
         * The scenario runner, which holds it across its child's resumes after
         * the device's error 719, and the validation harness take it.
         */
        @ModuleAllocation {
            module = "src/device_lock.py";
            role = ModuleRole::modelled;
        }
        port claimOut : DeviceClaimPort;
    }

    /* --- The decision tools (prompt 112; REQ-D01 to REQ-D07; prompt 126: REQ-D09) --- */

    part def ReleaseBatch {
        doc /*
         * Runs one release of the equipment dust scenario's source at each
         * spot of a lattice over the air, on the normal operation flow state
         * read from a stored run file, through scripts/run_scenario.py, and
         * reads each run's frames into the release record: per unit release,
         * the first time each candidate point reaches each level of a ladder,
         * and the last time the room was at or above each. It writes one
         * record per spot whole, so a killed batch resumes.
         *
         * Each run goes in segments until the room holds clean or a cap, and
         * the batch file is assembled from the spots' records (REQ-D01).
         */
        @ModuleAllocation {
            module = "src/release_batch.py";
            role = ModuleRole::modelled;
        }
        port configIn : ~ConfigurationPort;
        port gridIn : ~GridPort;
        port recordOut : ReleaseRecordPort;
    }

    part def DecisionReference {
        doc /*
         * Answers the four questions from the release record alone, as pure
         * functions that import nothing of the solvers: detection at a noise
         * floor, coverage with region weights and a time budget, greedy
         * placement, backtracking with the release's time and size unknown,
         * and the whole room's clean time. Between ladder levels it
         * interpolates in the logarithm of the level. The page must give its
         * answers.
         *
         * Detection is read over a release size, and greedy placement breaks
         * ties to the lowest index (REQ-D02 to REQ-D06).
         */
        @ModuleAllocation {
            module = "src/decision_reference.py";
            role = ModuleRole::modelled;
        }
        port recordIn : ~ReleaseRecordPort;
    }

    part def QuickEstimate {
        doc /*
         * Estimates every release of the batch's lattice in one room state
         * in about a minute, on the processor, from the state's settled flow
         * alone (prompt 126): one implicit march of the transport equation,
         * its matrix factored once and solved for many releases together. It
         * gives which places reach the noise floor and when the room falls
         * back below its class limit, is judged against the full batches by
         * the gate configs/decision/room_states.yaml states, and chooses one
         * sensor layout over many states: the places added one at a time,
         * then exchanged while an exchange helps.
         *
         * A flow its stopping rule did not stop is refused. Its shares are
         * estimates; only a full batch's are quoted (REQ-D09).
         */
        @ModuleAllocation {
            module = "src/quick_estimate.py";
            role = ModuleRole::modelled;
        }
        port configIn : ~ConfigurationPort;
        port gridIn : ~GridPort;
    }

    part def DecisionPage {
        doc /*
         * The page that computes the four answers in the browser from the
         * release record, loading nothing from the network (REQ-D07), and
         * states them first, with their assumptions and limits in words, at
         * once on any change (REQ-U01 to REQ-U04). Its arithmetic is
         * site/decision_tools/decision.js, a browser script that follows the
         * reference line by line; the record reaches it through
         * scripts/page_data.py, which writes the record's own values for the
         * page's folder. Built in prompt 113.
         */
        @ModuleAllocation {
            module = "site/decision_tools/decision.js";
            role = ModuleRole::modelled;
        }
        port recordIn : ~ReleaseRecordPort;
    }

    /* --- The compiled core and the product scripts (migration slice 4, prompt 119) --- */

    part def CompiledCore {
        doc /*
         * The compiled core on the CPU (ADR-017): the C++20 library cfdcore
         * and its nanobind module _cfdcore, built by CMake from core/ out of
         * the source tree, with core/cuda/ added only when CFD_CORE_CUDA is on.
         * Its modules mirror the reference's (reduce, layout, grid, scalar,
         * transport, channels, arrival, recovery, march, momentum, multigrid,
         * dense, pressure, elementary, positions, turbulence, walls, stopping,
         * flow) and are verified module by module by the parity tests, not
         * modelled one by one (REQ-N03). It holds a run's fields resident: the
         * class step and the march, and the steady flow solve's outer
         * iteration, in double precision, allocating nothing inside a step.
         * It receives arrays and scalars and returns plain data: it knows
         * nothing of the configuration, the boundary segments' names or types,
         * file I/O or logging, and reports a condition a run can meet as a
         * status, which the binding raises as an exception of the core's own
         * carrying its numbers; a caller's programming error is a
         * std::invalid_argument. The binding imports nothing from src.
         */
        @ModuleAllocation {
            module = "core/";
            role = ModuleRole::modelled;
        }
    }

    part def DeviceCore {
        doc /*
         * The CUDA port of the compiled core (ADR-018): the library
         * cfdcore_cuda under core/cuda/, built for sm_89 when CFD_CORE_CUDA is
         * on and linked into _cfdcore, which then answers cuda_device(). Every
         * stage of a cuda run is on the device: the march (the class step, the
         * observation and the recovery) and the flow solve (the momentum
         * predictor, the pressure correction, the turbulence model and its
         * walls, the outer iteration), each the CPU core's bit for bit, its
         * per-element expressions shared with the CPU core or transcribed from
         * it, under --fmad=false, IEEE division and square root and no flush
         * of subnormals; a chunk of steps or outer iterations is one CUDA
         * graph, and the multigrid's coarsest level is formed on the host by
         * the CPU core's eigensolver. A CUDA error is a status carrying the
         * runtime's number, which the binding raises as _cfdcore.DeviceError.
         * Like the CPU core it knows nothing of the configuration, the
         * segments, files or logging. CI has no device: its tests run on the
         * machine of record.
         */
        @ModuleAllocation {
            module = "core/cuda/";
            role = ModuleRole::modelled;
        }
    }

    part def CoreBackend {
        doc /*
         * Runs a scenario and its steady solves on the compiled core under
         * solver.backend core, and under cuda with the whole run on the device
         * (the march, prompt 102, and the flow solve, prompt 105, whose
         * resident flow state the device's march copies on the device),
         * recorded in the run file and refused where the module was built
         * without CUDA or finds no device. It builds each of the core's
         * modules from the reference's own arguments, hands the core plain
         * data and maps what it returns to the reference's types and
         * exceptions; gives the reference's run its march in the core (the
         * CoreMarch mixin that time_integration composes into its CoreRun:
         * batches between output steps, each batch's rows taken on their
         * arrays and, under cuda, written on a thread of their own while the
         * device runs the next batch, the alert monitor on the readings the
         * core returns; a device error marked with where the run stood, and
         * the scenario runner's test-only fault); solves each steady flow
         * state's outer iterations in the core with the reference's set-up,
         * checkpoints and log lines; and gives time_integration and the
         * benchmark harness the one factory of a steady solver on either
         * backend. It imports _cfdcore inside the functions that call it, so
         * it loads where the core is not built; it imports nothing of the
         * run's module and computes nothing itself.
         */
        @ModuleAllocation {
            module = "src/core_backend.py";
            role = ModuleRole::modelled;
        }
        port configIn : ~ConfigurationPort;
        port gridIn : ~GridPort;
        port layoutIn : ~LayoutPort;
        port coverageIn : ~CoveragePort;
    }

    part def ScenarioRunner {
        doc /*
         * Runs a scenario file under tier 1, or a transient file under tier 2,
         * from the command line and summarises it: the intervals, the flow
         * states solved and reused, the steps, each class's budget closure,
         * the recovery outputs, the alerts and each sensor's latency per
         * contaminating event; it continues a run from its checkpoint
         * (--restart) and may reuse another run file's flow states
         * (--flows-from). A cuda run takes the device's lock first and runs
         * the scenario in a child of its own that inherits the lock, resumed
         * from the run file's last checkpoint after the device's error 719, at
         * most twice; an interrupt reaches the runner alone, which passes it
         * on. The run itself is time_integration's: it solves, marches and
         * writes nothing of its own.
         */
        @ModuleAllocation {
            module = "scripts/run_scenario.py";
            role = ModuleRole::modelled;
        }
        port configIn : ~ConfigurationPort;
    }

    part def ReleaseBatchRunner {
        doc /*
         * Runs the release batch (REQ-D01) from the command line: each spot
         * without a record in its work folder through scripts/run_scenario.py,
         * which takes the device's lock for a cuda run, its record written
         * whole, so a killed batch is resumed by the same command; then it
         * assembles the batch file and copies it out. The batch, its spots
         * and its records are src/release_batch.py's: it computes nothing of
         * its own.
         */
        @ModuleAllocation {
            module = "scripts/run_release_batch.py";
            role = ModuleRole::modelled;
        }
    }

    part def PageDataConverter {
        doc /*
         * Converts the release batch's file into the decision page's data
         * (REQ-D07): one script file the page loads from its own folder, its
         * arrays the record's own values bit for bit, only the candidate
         * points thinned to a stated spacing and the configured sensors always
         * kept, "never" and "above at the run's end" kept as +inf and -inf.
         * Its output is deterministic, and its SHA-256 is written beside it.
         * It computes no answer: the page and the decision reference do.
         */
        @ModuleAllocation {
            module = "scripts/page_data.py";
            role = ModuleRole::modelled;
        }
        port configIn : ~ConfigurationPort;
        port gridIn : ~GridPort;
        port recordIn : ~ReleaseRecordPort;
    }

    part def SiteFigures {
        doc /*
         * Writes the website's figures (prompt 123) as one file of numbers:
         * the coverage of the original and the best layouts, in sample and on
         * spots not chosen on, every spot's clean time, the tracing's counts
         * and one release traced, from the release record through the decision
         * reference, and the flow solve's convergence record from a run file
         * (REQ-V04). Its answers are the reference's; the held-out draw is its
         * own. The file regenerates to the same bytes, and a check compares
         * them.
         */
        @ModuleAllocation {
            module = "scripts/site_figures.py";
            role = ModuleRole::modelled;
        }
        port configIn : ~ConfigurationPort;
        port gridIn : ~GridPort;
        port recordIn : ~ReleaseRecordPort;
    }

    part def SiteData {
        doc /*
         * Writes one room's data file for the website (prompt 124): the
         * room's drawing, the release records packed small, its flow's
         * velocity at the cell centres and eddy viscosity as integers, and
         * one release's plume as grey levels. For a room after failures it
         * also says what the room lost against the room as designed, whose
         * places it is judged with. Its answers are the decision
         * reference's, read as the website's figures read them, and a check
         * unpacks a file and compares it with the records and the run.
         */
        @ModuleAllocation {
            module = "scripts/site_data.py";
            role = ModuleRole::modelled;
        }
        port configIn : ~ConfigurationPort;
        port gridIn : ~GridPort;
        port recordIn : ~ReleaseRecordPort;
    }

    part def RoomStates {
        doc /*
         * Takes a stated list of room states to their answers (prompt 126,
         * a part since prompt 127): it solves each state's flow through the
         * scenario runner, or finds it in a run file that already holds it,
         * takes a flow still settling at the room's iteration cap to a later
         * one, and writes each settled flow's quick estimate as a file. A
         * state whose flow never settles gets no estimate, and
         * capped.json says how its flow ended.
         */
        @ModuleAllocation {
            module = "scripts/room_states.py";
            role = ModuleRole::modelled;
        }
        port configIn : ~ConfigurationPort;
        port gridIn : ~GridPort;
    }

    part def VisualFrames {
        doc /*
         * The data side of the Phase 7 renderer: reads a scenario's run file
         * and derives what each frame shows, apart from any drawing: one
         * counter channel over its limit, each sensor's state on each stored
         * frame for the configured layout and the searched one, the layouts'
         * first alarms from the step-resolved arrival maps, the playback
         * clock, the flow state in force at a time, the tracers the stored
         * face velocities carry, where each event enters the room and the
         * share of each class deposited. The channel's classes and limit come
         * from the run's own configuration. It draws nothing and writes no
         * run file.
         */
        @ModuleAllocation {
            module = "scripts/visual_frames.py";
            role = ModuleRole::modelled;
        }
        port configIn : ~ConfigurationPort;
        port gridIn : ~GridPort;
    }

    part def Visualizer {
        doc /*
         * Draws the Phase 7 scenario frames as stills and videos, and the
         * deposition figure (REQ-V01 to REQ-V03): the room at its true
         * proportion with one channel over its ISO 14644-1 limit on one
         * logarithmic scale, the moving air as tracers, the two sensor
         * layouts with their states, and under the room a strip per layout
         * with its first alarm. What a frame shows comes from
         * scripts/visual_frames.py: it derives nothing itself.
         */
        @ModuleAllocation {
            module = "scripts/visualize.py";
            role = ModuleRole::modelled;
        }
    }

    part def CleanRoomSimulation {
        doc /*
         * The system, as far as the model holds it: the transport march's
         * seven parts, the foundation's five (prompt 116), the flow solve's
         * nine (prompt 117), the decision tools' batch, reference and page
         * (prompt 112), operating the room's four (prompt 118): the
         * scenario manager, sensor placement, the march's records and the
         * device's lock, and migration slice 4's eight (prompt 119): the
         * compiled core, its CUDA port and their backend, and the scripts that
         * run a scenario, run and convert the release batch and draw the
         * frames. Prompt 124 adds the script that writes the website's
         * figures, and prompt 126 the one that writes its rooms' data,
         * the quick estimate of a room state and the script that runs it
         * over a list of states.
         */

        part particles : ParticlePhysics;
        part boundary_concentration : ConcentrationBoundary;
        part scalar_scheme : ScalarScheme;
        part solver_transport : TransportSolver;
        part time_integration : March;
        part monitor : AlertMonitor;
        part io_manager : RunFile;

        part config : ConfigurationLoader;
        part constants : PhysicalConstants;
        part boundary_registry : BoundaryRegistry;
        part mesh : MeshBuilder;
        part staggered : FieldLayout;
        part solver_staggered : FlowSolver;
        part scenarios : ScenarioManager;

        part boundary_staggered : VelocityBoundary;
        part boundary_vents : VentBoundary;
        part momentum : MomentumPredictor;
        part pressure : PressureCorrection;
        part multigrid : MultigridPreconditioner;
        part stopping : StoppingRule;
        part turbulence : TurbulenceModel;
        part forces : ObstacleForces;

        part release_batch : ReleaseBatch;
        part decision_reference : DecisionReference;
        part decision_page : DecisionPage;
        part quick_estimate : QuickEstimate;

        part placement : SensorPlacement;
        part march_records : MarchRecords;
        part device_lock : DeviceLock;

        part cpu_core : CompiledCore;
        part device_core : DeviceCore;
        part core_backend : CoreBackend;
        part run_scenario : ScenarioRunner;
        part release_batch_runner : ReleaseBatchRunner;
        part page_data : PageDataConverter;
        part site_figures : SiteFigures;
        part site_data : SiteData;
        part room_states : RoomStates;
        part visual_frames : VisualFrames;
        part visualize : Visualizer;

        /* The configuration (REQ-C01) */
        interface configToParticles : ConfigurationContract
            connect config.configOut to particles.configIn;
        interface configToBoundary : ConfigurationContract
            connect config.configOut to boundary_concentration.configIn;
        interface configToTransport : ConfigurationContract
            connect config.configOut to solver_transport.configIn;
        interface configToMarch : ConfigurationContract
            connect config.configOut to time_integration.configIn;
        interface configToMonitor : ConfigurationContract
            connect config.configOut to monitor.configIn;

        /* The mesh */
        interface gridToBoundary : GridContract
            connect mesh.gridOut to boundary_concentration.gridIn;
        interface gridToScheme : GridContract
            connect mesh.gridOut to scalar_scheme.gridIn;
        interface gridToTransport : GridContract
            connect mesh.gridOut to solver_transport.gridIn;
        interface gridToMarch : GridContract
            connect mesh.gridOut to time_integration.gridIn;
        interface gridToMonitor : GridContract
            connect mesh.gridOut to monitor.gridIn;

        /* What the march is given */
        interface flowToMarch : FlowStateContract
            connect solver_staggered.flowOut to time_integration.flowIn;
        interface flowToBoundary : FlowStateContract
            connect solver_staggered.flowOut to boundary_concentration.flowIn;
        interface planToMarch : IntervalPlanContract
            connect scenarios.planOut to time_integration.planIn;

        /* The step */
        interface propertiesToBoundary : ParticlePropertiesContract
            connect particles.propertiesOut to boundary_concentration.propertiesIn;
        interface propertiesToTransport : ParticlePropertiesContract
            connect particles.propertiesOut to solver_transport.propertiesIn;
        interface conditionsToTransport : ConcentrationConditionsContract
            connect boundary_concentration.conditionsOut to solver_transport.conditionsIn;
        interface schemeToTransport : ScalarSchemeContract
            connect scalar_scheme.scheme to solver_transport.schemeClient;
        interface transportToMarch : TransportStepContract
            connect solver_transport.step to time_integration.stepClient;

        /* What is observed and what is kept */
        interface fieldsToMonitor : ObservedFieldsContract
            connect time_integration.fieldsOut to monitor.fieldsIn;
        interface monitorToMarch : SensorRecordContract
            connect monitor.recordOut to time_integration.sensorIn;
        interface marchToRunFile : TransportRecordsContract
            connect time_integration.recordsOut to io_manager.recordsIn;
        interface budgetToRunFile : BudgetContract
            connect solver_transport.budgetOut to io_manager.budgetIn;
        interface arrivalToRunFile : ArrivalRecordContract
            connect monitor.arrivalOut to io_manager.arrivalIn;

        /* The foundation (prompt 116): what the configuration, the constants,
         * the mesh, the layout and the registry hand the parts that read them */
        interface configToMesh : ConfigurationContract
            connect config.configOut to mesh.configIn;
        interface configToStaggered : ConfigurationContract
            connect config.configOut to staggered.configIn;
        interface configToRegistry : ConfigurationContract
            connect config.configOut to boundary_registry.configIn;
        interface configToFlowSolver : ConfigurationContract
            connect config.configOut to solver_staggered.configIn;
        interface configToScenarios : ConfigurationContract
            connect config.configOut to scenarios.configIn;
        interface gridToStaggered : GridContract
            connect mesh.gridOut to staggered.gridIn;
        interface gridToFlowSolver : GridContract
            connect mesh.gridOut to solver_staggered.gridIn;
        interface gridToScenarios : GridContract
            connect mesh.gridOut to scenarios.gridIn;
        interface constantsToParticles : ConstantsContract
            connect constants.constantsOut to particles.constantsIn;
        interface layoutToBoundary : LayoutContract
            connect staggered.layoutOut to boundary_concentration.layoutIn;
        interface layoutToTransport : LayoutContract
            connect staggered.layoutOut to solver_transport.layoutIn;
        interface layoutToMarch : LayoutContract
            connect staggered.layoutOut to time_integration.layoutIn;
        interface layoutToFlowSolver : LayoutContract
            connect staggered.layoutOut to solver_staggered.layoutIn;
        interface coverageToBoundary : CoverageContract
            connect boundary_registry.coverageOut to boundary_concentration.coverageIn;
        dependency scenariosBuildTheRegistry from scenarios to boundary_registry {
            doc /*
             * The scenario manager builds each interval's boundary registry from
             * the interval's configuration and hands it to the vents' runs and
             * to the concentration boundary. It reads no coverage itself, so no
             * item flows to it (prompt 118).
             */
        }

        /* The decision tools (prompt 112) */
        interface configToBatch : ConfigurationContract
            connect config.configOut to release_batch.configIn;
        interface gridToBatch : GridContract
            connect mesh.gridOut to release_batch.gridIn;
        interface recordToReference : ReleaseRecordContract
            connect release_batch.recordOut to decision_reference.recordIn;
        interface recordToPage : ReleaseRecordContract
            connect release_batch.recordOut to decision_page.recordIn;
        dependency batchReadsSensorCells from release_batch to monitor {
            doc /*
             * The batch reads the configured sensors' cells (sensor_cells) to
             * add them to the record's points. It reads no reading of the
             * monitor: the record is read from the run's frames.
             */
        }
        dependency batchReadsFlowFingerprint from release_batch to scenarios {
            doc /*
             * The batch records the flow state's fingerprint (flow_fingerprint)
             * in the record's provenance.
             */
        }
        dependency batchReadsRunFiles from release_batch to io_manager {
            doc /*
             * The batch reads each run's /transport/ frames, TransportFrames as
             * the run file writes them, after scripts/run_scenario.py has made
             * the run. It does not import the run file's module.
             */
        }
        dependency pageFollowsReference from decision_page to decision_reference {
            doc /*
             * The page's answers equal the reference's on the same records,
             * within a stated float tolerance (REQ-D07).
             */
        }

        /* Uses with no item of this slice between the two parts */
        dependency marchBuildsParticlePhysics from time_integration to particles {
            doc /*
             * The march builds the particle physics from the configuration and
             * hands it to the concentration boundary and the transport solver.
             * It reads nothing of it.
             */
        }
        dependency scenariosBuildConcentrationBoundary from scenarios to boundary_concentration {
            doc /*
             * The scenario manager builds the concentration boundary of each
             * interval from the interval's boundary segments and hands it to
             * the march, which hands its conditions to the transport solver. It
             * reads none of them (prompt 118).
             */
        }
        dependency scenariosReadParticlePhysics from scenarios to particles {
            doc /*
             * The scenario manager is handed the particle physics, which it
             * passes to each interval's concentration boundary. It reads none
             * of the properties (prompt 118).
             */
        }

        /* The flow solve (prompt 117): what the configuration, the mesh, the
         * layout and the registry hand its parts */
        interface configToVelocityBoundary : ConfigurationContract
            connect config.configOut to boundary_staggered.configIn;
        interface configToVents : ConfigurationContract
            connect config.configOut to boundary_vents.configIn;
        interface configToMomentum : ConfigurationContract
            connect config.configOut to momentum.configIn;
        interface configToPressure : ConfigurationContract
            connect config.configOut to pressure.configIn;
        interface configToTurbulence : ConfigurationContract
            connect config.configOut to turbulence.configIn;
        interface configToForces : ConfigurationContract
            connect config.configOut to forces.configIn;
        interface gridToVelocityBoundary : GridContract
            connect mesh.gridOut to boundary_staggered.gridIn;
        interface gridToVents : GridContract
            connect mesh.gridOut to boundary_vents.gridIn;
        interface gridToMomentum : GridContract
            connect mesh.gridOut to momentum.gridIn;
        interface gridToPressure : GridContract
            connect mesh.gridOut to pressure.gridIn;
        interface gridToTurbulence : GridContract
            connect mesh.gridOut to turbulence.gridIn;
        interface gridToForces : GridContract
            connect mesh.gridOut to forces.gridIn;
        interface layoutToVelocityBoundary : LayoutContract
            connect staggered.layoutOut to boundary_staggered.layoutIn;
        interface layoutToVents : LayoutContract
            connect staggered.layoutOut to boundary_vents.layoutIn;
        interface layoutToMomentum : LayoutContract
            connect staggered.layoutOut to momentum.layoutIn;
        interface layoutToPressure : LayoutContract
            connect staggered.layoutOut to pressure.layoutIn;
        interface layoutToTurbulence : LayoutContract
            connect staggered.layoutOut to turbulence.layoutIn;
        interface coverageToVelocityBoundary : CoverageContract
            connect boundary_registry.coverageOut to boundary_staggered.coverageIn;
        interface coverageToVents : CoverageContract
            connect boundary_registry.coverageOut to boundary_vents.coverageIn;
        interface coverageToTurbulence : CoverageContract
            connect boundary_registry.coverageOut to turbulence.coverageIn;

        /* The flow solve: the velocity conditions and what the loop hands on */
        interface ventsToVelocityBoundary : VelocityConditionsContract
            connect boundary_vents.conditionsOut to boundary_staggered.ventsIn;
        interface ventsToConcentrationBoundary : VelocityConditionsContract
            connect boundary_vents.conditionsOut to boundary_concentration.ventsIn;
        interface ventsToTurbulence : VelocityConditionsContract
            connect boundary_vents.conditionsOut to turbulence.ventsIn;
        interface conditionsToMomentum : VelocityConditionsContract
            connect boundary_staggered.conditionsOut to momentum.conditionsIn;
        interface conditionsToPressure : VelocityConditionsContract
            connect boundary_staggered.conditionsOut to pressure.conditionsIn;
        interface conditionsToFlowSolver : VelocityConditionsContract
            connect boundary_staggered.conditionsOut to solver_staggered.conditionsIn;
        interface conditionsToTurbulence : VelocityConditionsContract
            connect boundary_staggered.conditionsOut to turbulence.conditionsIn;
        interface turbulenceToFlowSolver : TurbulenceStateContract
            connect turbulence.turbulenceOut to solver_staggered.turbulenceIn;
        interface schemeToTurbulence : ScalarSchemeContract
            connect scalar_scheme.scheme to turbulence.schemeClient;
        interface forcesToMarch : ObstacleForceContract
            connect forces.forcesOut to time_integration.forcesIn;
        interface flowToRunFile : FlowStateContract
            connect solver_staggered.flowOut to io_manager.flowIn;

        /* The flow solve: hand-offs inside the outer loop, and uses with no item */
        dependency pressureReadsThePrediction from pressure to momentum {
            doc /*
             * The pressure correction takes the momentum prediction of the same
             * outer iteration (MomentumPrediction: the predicted faces and the
             * un-relaxed diagonals, positive exactly at the unknown faces),
             * which forms d = A / a_p. A hand-off inside the outer loop: no part
             * outside the flow solve reads it.
             */
        }
        dependency pressurePreconditionedByMultigrid from pressure to multigrid {
            doc /*
             * The pressure correction builds the multigrid hierarchy from its
             * five-point coefficients once per correction and preconditions each
             * conjugate gradient iteration with one V-cycle; under the jacobi
             * key it does not call it. Inside the outer loop.
             */
        }
        dependency flowSolverPredictsMomentum from solver_staggered to momentum {
            doc /*
             * The outer loop builds the momentum predictor and calls it once per
             * outer iteration, with the effective and the wall viscosity of the
             * coupled solve and, for a time step, the time derivative. Inside the
             * outer loop.
             */
        }
        dependency flowSolverCorrectsPressure from solver_staggered to pressure {
            doc /*
             * The outer loop builds the pressure corrector and calls it after
             * each prediction, keeping its corrected faces and pressure, and
             * reads its flux scale, its mass imbalance and its counts. Inside
             * the outer loop.
             */
        }
        dependency flowSolverAsksTheStoppingRule from solver_staggered to stopping {
            doc /*
             * The outer loop builds the error_estimate rule and hands it each
             * outer iteration's velocity step, the continuity readings and, with
             * the turbulence model, the eddy viscosity's step and scale; the
             * rule answers whether the solve has stopped. Its window, version
             * and readings go into the state's convergence record, which the
             * flow solver hands on.
             */
        }
        dependency schemeBorrowsQuickFaceValues from scalar_scheme to momentum {
            doc /*
             * The scalar scheme computes the transport's unlimited QUICK face
             * value with the momentum predictor's quick_face_values, so the
             * flow and the particles use one quadratic. A function, no item.
             */
        }
        dependency scenariosCheckTheVents from scenarios to boundary_vents {
            doc /*
             * The scenario manager derives each interval's vent faces once, to
             * refuse a replacement vent that covers no face of the mesh before a
             * run. It keeps nothing of them, so no item flows to it (prompt
             * 118).
             */
        }
        dependency marchBuildsTheVelocityBoundary from time_integration to boundary_staggered {
            doc /*
             * The march builds each interval's velocity boundary from the
             * interval's configuration and hands it to the flow solver it
             * builds. It reads no condition itself.
             */
        }

        /* Operating the room (prompt 118): what the configuration, the mesh, the
         * layout and the registry hand placement */
        interface configToPlacement : ConfigurationContract
            connect config.configOut to placement.configIn;
        interface gridToPlacement : GridContract
            connect mesh.gridOut to placement.gridIn;
        interface layoutToPlacement : LayoutContract
            connect staggered.layoutOut to placement.layoutIn;
        interface coverageToPlacement : CoverageContract
            connect boundary_registry.coverageOut to placement.coverageIn;

        /* Operating the room: uses with no item of this design between the two parts */
        dependency placementReadsRunFiles from placement to io_manager {
            doc /*
             * Placement reads each scored run's file: its arrival maps, or its
             * stored frames when the maps are absent or refused, the
             * configuration it records, and its frames again for the all-clear
             * units. It writes nothing to it, and the checks of the thresholds,
             * the onsets and the real numbers it applies are the run file's own.
             */
        }
        dependency placementReadsTheChannels from placement to monitor {
            doc /*
             * Placement reads the counter's channels by the monitor's rule (each
             * class and every larger one, channel_sum and checked_channels) and
             * which events carry contamination and when they start
             * (contaminating_events), so that its maps and the monitor's read the
             * same channels from the same onsets. Functions, no item.
             */
        }
        dependency placementReadsFlowFingerprint from placement to scenarios {
            doc /*
             * Placement reads each interval's flow fingerprint
             * (flow_fingerprint) to find the times an event's end changes the
             * scenario's flow state, and marks a latency that falls after such a
             * switch. A function, no item.
             */
        }
        dependency batchReadsTheCandidates from release_batch to placement {
            doc /*
             * The release batch takes placement's candidate cells (candidates)
             * over the mountable set and the free air as the record's points,
             * before the configured sensors are added. It reads no layout or
             * score: the decision reference and the page answer from the record.
             */
        }
        dependency marchKeepsItsRecords from time_integration to march_records {
            doc /*
             * The march steps each interval by the march's records' IntervalPlan,
             * hands on_step a MarchStep after each step's writes, copies the
             * budgets with copies_of and reads the recovery challenge's 100:1
             * constants. The records are types and constants: no data flows.
             */
        }
        dependency marchRecordsHoldAlerts from march_records to monitor {
            doc /*
             * A MarchStep holds the alerts the step opened or closed, as the
             * monitor's Alert records. A type, no item.
             */
        }
        dependency marchRecordsCopyBudgets from march_records to solver_transport {
            doc /*
             * A MarchStep holds copies of the transport solver's budgets after
             * the step, MassBudget records copied by copies_of. A type, no item.
             */
        }

        /* Migration slice 4 (prompt 119): what the configuration, the mesh, the
         * layout, the registry and the release batch hand the core's backend and
         * the scripts */
        interface configToCoreBackend : ConfigurationContract
            connect config.configOut to core_backend.configIn;
        interface gridToCoreBackend : GridContract
            connect mesh.gridOut to core_backend.gridIn;
        interface layoutToCoreBackend : LayoutContract
            connect staggered.layoutOut to core_backend.layoutIn;
        interface coverageToCoreBackend : CoverageContract
            connect boundary_registry.coverageOut to core_backend.coverageIn;
        interface configToRunner : ConfigurationContract
            connect config.configOut to run_scenario.configIn;
        interface configToPageData : ConfigurationContract
            connect config.configOut to page_data.configIn;
        interface gridToPageData : GridContract
            connect mesh.gridOut to page_data.gridIn;
        interface recordToPageData : ReleaseRecordContract
            connect release_batch.recordOut to page_data.recordIn;
        interface configToSiteFigures : ConfigurationContract
            connect config.configOut to site_figures.configIn;
        interface gridToSiteFigures : GridContract
            connect mesh.gridOut to site_figures.gridIn;
        interface recordToSiteFigures : ReleaseRecordContract
            connect release_batch.recordOut to site_figures.recordIn;
        interface configToQuickEstimate : ConfigurationContract
            connect config.configOut to quick_estimate.configIn;
        interface gridToQuickEstimate : GridContract
            connect mesh.gridOut to quick_estimate.gridIn;
        interface configToSiteData : ConfigurationContract
            connect config.configOut to site_data.configIn;
        interface gridToSiteData : GridContract
            connect mesh.gridOut to site_data.gridIn;
        interface recordToSiteData : ReleaseRecordContract
            connect release_batch.recordOut to site_data.recordIn;
        interface configToRoomStates : ConfigurationContract
            connect config.configOut to room_states.configIn;
        interface gridToRoomStates : GridContract
            connect mesh.gridOut to room_states.gridIn;
        interface configToFrames : ConfigurationContract
            connect config.configOut to visual_frames.configIn;
        interface gridToFrames : GridContract
            connect mesh.gridOut to visual_frames.gridIn;

        /* Migration slice 4: the binding, which no import shows */
        dependency backendCallsTheCpuCore from core_backend to cpu_core {
            doc /*
             * The backend imports _cfdcore inside the functions that call it and
             * builds the CPU core's modules from the reference's arguments (Grid2,
             * ScalarScheme2, TransportSolver2, March2, MomentumPredictor2,
             * PressureCorrector2, KEpsilon2, TurbulenceBoundary2, StoppingRule2,
             * Flow2), handing them arrays and scalars and mapping the plain data and
             * the statuses they return to the reference's types and exceptions. The
             * binding is a compiled module, not a file under src/, so no import of the
             * source graph shows this connection.
             */
        }
        dependency backendCallsTheDevice from core_backend to device_core {
            doc /*
             * Under solver.backend cuda the backend builds the device's march
             * (DeviceMarch2) and flow solve (DeviceFlow2 on the device's predictor,
             * corrector, turbulence model and walls) through the same _cfdcore module,
             * built with CFD_CORE_CUDA, and maps a _cfdcore.DeviceError to the place
             * the run stood. No import of the source graph shows it, as for the CPU
             * core.
             */
        }

        /* Migration slice 4: the core's backend's uses with no item between the two parts */
        dependency marchRunsOnTheCore from time_integration to core_backend {
            doc /*
             * The march composes the backend's CoreMarch into its CoreRun under a
             * compiled backend, builds each steady solver through steady_solver and
             * reads device_stages for the run file; each import is made inside the
             * call that needs it, so the backend's import of the march's records and
             * the march's of the backend form no cycle of a module's load.
             */
        }
        dependency backendReadsConcentrationFaces from core_backend to boundary_concentration {
            doc /*
             * The backend hands the core a class's ConcentrationFaces and
             * Recirculation fields by name (set_interval) and the surface codes the
             * budget books deposition to. No item of the design flows: the fields are
             * read as the transport solver reads them.
             */
        }
        dependency backendReadsVelocityBoundary from core_backend to boundary_staggered {
            doc /*
             * The backend reads a StaggeredBoundary's tangential conditions, outlet
             * faces, wall faces and vents for the core's predictor, corrector and
             * walls, in the edges' orders the core holds. A type and its methods, no
             * item.
             */
        }
        dependency backendWritesRunFiles from core_backend to io_manager {
            doc /*
             * The backend's march writes each batch's rows through the run's RunFile,
             * as the reference's march writes them one by one. It reads no file of its
             * own.
             */
        }
        dependency backendSharesMarchRecords from core_backend to march_records {
            doc /*
             * The backend steps the march's IntervalPlan, hands on_step a MarchStep,
             * copies the budgets with copies_of and reads the recovery tracker through
             * RecoveryTrackerView, the records both runs share so that neither imports
             * the other. Types and constants.
             */
        }
        dependency backendFeedsTheMonitor from core_backend to monitor {
            doc /*
             * The backend hands the alert monitor the readings and channels the core's
             * march returns (update_from_readings, update_from_chunk) and sets the
             * arrival tracker from the core's state. The monitor still never writes a
             * field.
             */
        }
        dependency backendReadsMultigridConstants from core_backend to multigrid {
            doc /*
             * The backend reads the multigrid's four constants and hands them to the
             * core's corrector. Constants, no item.
             */
        }
        dependency backendBuildsParticlePhysics from core_backend to particles {
            doc /*
             * The backend builds ParticlePhysics from the configuration for the core's
             * class step, as the march does. A type, no item.
             */
        }
        dependency backendReadsPressureCorrector from core_backend to pressure {
            doc /*
             * The backend builds the core's corrector from a PressureCorrector's
             * arguments, reads its two constants and returns a correction as
             * PressureCorrection and a breakdown as the reference's error.
             */
        }
        dependency backendRunsTheScenario from core_backend to scenarios {
            doc /*
             * The backend's march reads the scenario manager's intervals (Interval)
             * and the manager itself where the reference's march does.
             */
        }
        dependency backendSolvesTheFlow from core_backend to solver_staggered {
            doc /*
             * The backend's CoreSolver subclasses StaggeredSolver, replaces
             * solve_steady with the core's outer iteration and keeps the reference's
             * set-up, checkpoints, log lines and FlowState; it refuses
             * solve_transient.
             */
        }
        dependency backendMapsTheBudget from core_backend to solver_transport {
            doc /*
             * The backend makes a MassBudget of a budget's ten terms by name, in
             * DEPOSIT_SURFACES' order, and a ConservationBreachError of the core's
             * breach.
             */
        }
        dependency backendReadsTheStoppingRule from core_backend to stopping {
            doc /*
             * The backend builds the core's StoppingRule2 from the rule's arguments,
             * hands it RATE_WINDOW, which the core does not hold, and records the
             * rule's version.
             */
        }
        dependency backendReadsTheTurbulenceModel from core_backend to turbulence {
            doc /*
             * The backend builds the core's KEpsilon2 and TurbulenceBoundary2 from the
             * reference's arguments and constants, returns their results as
             * TurbulenceState and TurbulenceConditions and a positivity failure as
             * PositivityError.
             */
        }

        /* Migration slice 4: the scripts' uses with no item between the two parts */
        dependency runnerRunsOnTheCore from run_scenario to core_backend {
            doc /*
             * The runner reads the device's error 719 from a child's failure
             * (DEVICE_LOST_ERROR, device_error_number, PLACE_ATTR) to resume it, and
             * sets the test-only fault (inject_device_fault).
             */
        }
        dependency runnerHoldsTheDevice from run_scenario to device_lock {
            doc /*
             * A cuda run takes the device's lock before its child starts and hands the
             * child the lock's file (DeviceLock, hold_for_device, INHERITED_FD_ENV):
             * the DeviceClaim item. No contract of the model carries the claim, so
             * this is a dependency.
             */
        }
        dependency runnerReadsRunFiles from run_scenario to io_manager {
            doc /*
             * The runner reads the run file it summarises and its recovery record
             * (RunFile, RecoveryRecord).
             */
        }
        dependency runnerReadsAlerts from run_scenario to monitor {
            doc /*
             * The runner prints the alerts the run opened, as the monitor's Alert
             * records. A type.
             */
        }
        dependency runnerReadsTransientFailures from run_scenario to solver_staggered {
            doc /*
             * The runner reports a tier-2 step at its cap (TransientStepError). A
             * type.
             */
        }
        dependency runnerReadsConservationBreaches from run_scenario to solver_transport {
            doc /*
             * The runner reports a class's leftover at REQ-T05's limit
             * (ConservationBreachError). A type.
             */
        }
        dependency runnerRunsTheMarch from run_scenario to time_integration {
            doc /*
             * The runner calls the march's run and reads its records (run, RunRecord,
             * TransientRunRecord, Provenance, FlowNotConvergedError): the run is the
             * march's.
             */
        }
        dependency batchRunnerRunsTheBatch from release_batch_runner to release_batch {
            doc /*
             * The runner loads the batch's specification, sets up its work folder,
             * runs each spot and writes the batch file through the release batch's
             * functions (load_spec, setup, run_batch, write_batch).
             */
        }
        dependency pageDataReadsTheReference from page_data to decision_reference {
            doc /*
             * The converter reads the candidate rules the decision reference reads
             * (candidate_rules, left_out; prompt 120), so the page and the reference
             * leave out the same points. A function, no item.
             */
        }
        dependency pageDataReadsTheCandidates from page_data to placement {
            doc /*
             * The converter reads placement's candidate cells (candidates) to thin the
             * record's points along each mounting surface. A function, no item.
             */
        }
        dependency siteFiguresAskTheReference from site_figures to decision_reference {
            doc /*
             * The figures are the decision reference's answers (coverage, greedy,
             * clean_times, backtrack and their summaries). Functions, no item.
             */
        }
        dependency siteFiguresReadThePagesRules from site_figures to page_data {
            doc /*
             * The figures read the page's configuration through the converter's own
             * reader (load_page_spec), so the website and the page leave out the same
             * candidates. Functions, no item.
             */
        }
        dependency siteFiguresReadRunFiles from site_figures to io_manager {
            doc /*
             * The convergence figure is the record a run file keeps of its flow state
             * (RunFile).
             */
        }
        dependency siteFiguresReadTheConvergence from site_figures to solver_staggered {
            doc /*
             * The convergence record is the flow solver's (ConvergenceRecord). A type.
             */
        }
        dependency siteFiguresScaleTheImbalance from site_figures to pressure {
            doc /*
             * The summed imbalance is shown over the through-flow the stopping rule
             * scales it by (PressureCorrector.flux_scale).
             */
        }
        dependency siteFiguresBuildTheBoundary from site_figures to boundary_staggered {
            doc /*
             * The pressure corrector is built on the room's velocity boundary
             * (StaggeredBoundary), to read its flux scale.
             */
        }
        dependency quickEstimateReadsTheBatch from quick_estimate to release_batch {
            doc /*
             * The estimate releases at the batch's own spots, over its sources'
             * footprints, for its hold and cap, and reads at its places (load_spec,
             * BatchSetup, footprint), so its answers stand beside the records'.
             * Functions and types, no item.
             */
        }
        dependency quickEstimateReadsRunFiles from quick_estimate to io_manager {
            doc /*
             * A state's flow is read from the run file that kept it, and refused
             * unless its rule stopped it (RunFile.read_flow_state, required_stop).
             */
        }
        dependency quickEstimateReadsFlowFingerprint from quick_estimate to scenarios {
            doc /*
             * A flow is found in a run file by the state's own fingerprint
             * (flow_fingerprint). A function, no item.
             */
        }
        dependency quickEstimateFindsTheFans from quick_estimate to boundary_vents {
            doc /*
             * A machine's fan returns the dust it draws at its discharge: the faces
             * of each are the vents' runs (vent_runs).
             */
        }
        dependency quickEstimateBuildsTheRegistry from quick_estimate to boundary_registry {
            doc /*
             * It builds the state's boundary registry and hands it to the vents'
             * runs. It reads no coverage itself, so no item flows to it.
             */
        }
        dependency siteDataAsksTheReference from site_data to decision_reference {
            doc /*
             * A room's answers are the decision reference's (greedy, clean_times and
             * its summaries). Functions, no item.
             */
        }
        dependency siteDataReadsThePagesRules from site_data to page_data {
            doc /*
             * The room's usable places follow the page's own configuration
             * (load_page_spec). A function, no item.
             */
        }
        dependency siteDataReadsAsTheFigures from site_data to site_figures {
            doc /*
             * A room's records are read, and refused under another configuration, by
             * the figures' own reader (room_records), so the website has one reading
             * of a batch file. Functions, no item.
             */
        }
        dependency siteDataReadsRunFiles from site_data to io_manager {
            doc /*
             * The velocity, the eddy viscosity and the plume are a run file's
             * (RunFile).
             */
        }
        dependency roomStatesRunTheEstimate from room_states to quick_estimate {
            doc /*
             * The states, their configurations, the settled flow and the estimate
             * are the quick estimate's (load_states, state_mapping, settled_flow,
             * march). Functions and types, no item.
             */
        }
        dependency roomStatesReleaseAsTheBatch from room_states to release_batch {
            doc /*
             * The spots, the places and the scenario a flow is solved under are the
             * batch's (setup, spot_scenario), and so is the call of the scenario
             * runner as a program (script_runner). Functions, no item.
             */
        }
        dependency roomStatesReadRunFiles from room_states to io_manager {
            doc /*
             * A state's flow and its solve's checkpoint are read from the run file
             * that holds them (RunFile).
             */
        }
        dependency roomStatesReadFlowFingerprint from room_states to scenarios {
            doc /*
             * A flow is found in a run file by the state's own fingerprint
             * (flow_fingerprint). A function, no item.
             */
        }
        dependency roomStatesReadTheCheckpoint from room_states to solver_staggered {
            doc /*
             * Whether a flow at its cap was still settling is read from the solve's
             * own checkpoint and its residuals (SteadyCheckpoint). A type, no item.
             */
        }
        dependency framesReadRunFiles from visual_frames to io_manager {
            doc /*
             * The renderer's data side reads a run file's frames, maps, budgets and
             * configuration (RunFile) and refuses maps of another counting
             * (CUMULATIVE). It writes nothing to it.
             */
        }
        dependency framesReadTheChannels from visual_frames to monitor {
            doc /*
             * The renderer's data side reads the channels by the monitor's rule
             * (channel_sum), the sensors' cells (sensor_cells) and the contaminating
             * events (carries_contamination, contaminating_events), so what it draws
             * is what the sensors read. Functions, no item.
             */
        }
        dependency framesReadTheLatency from visual_frames to placement {
            doc /*
             * The renderer's data side reads each layout's first alarm by placement's
             * latency rule (latency). A function, no item.
             */
        }
        dependency framesReadTheTimeline from visual_frames to scenarios {
            doc /*
             * The renderer's data side reads the scenario manager's intervals for the
             * flow state in force at a time and where each event enters the room
             * (ScenarioManager).
             */
        }
        dependency framesReadTheBudgets from visual_frames to solver_transport {
            doc /*
             * The renderer's data side reads the run file's last budgets as MassBudget
             * records for each class's deposited share. A type.
             */
        }
        dependency visualizeDrawsTheFrames from visualize to visual_frames {
            doc /*
             * The drawing side draws what the data side derives; it derives nothing
             * itself.
             */
        }
    }

    part sim : CleanRoomSimulation {
        doc /* The system instance the satisfy links and the verification cases point at. */
    }
}
