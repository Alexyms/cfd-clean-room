package CFD_Views {
    doc /*
     * The diagrams' views (prompt 112, preamble a). The system's own part
     * definition (CFD_Architecture::CleanRoomSimulation) holds every part and
     * connection, and the Pilot's renderer stops after a thousand model
     * elements, so drawn whole it is incomplete. Each view here draws one
     * concern: the parts it needs, each with only the ports that concern
     * uses, and the connections between them.
     *
     * A view's part carries the system part's name and no definition, since a
     * part typed by its definition brings every port and every item behind
     * them into the drawing. The tool checks what the kernel cannot: each
     * part of a view is a part of the system, each port it shows is that
     * part's port with the same definition and direction, each connection is
     * the system's own (its name, its contract and its two ends), and every
     * connection of the system is drawn by some view. It refuses to write a
     * diagram the renderer marks as incomplete.
     */

    private import CFD_Interfaces::*;

    part def InputsView {
        doc /*
         * What the configuration and the mesh feed: every part that reads its
         * own keys of the configuration, and every part that shapes its arrays
         * on the grid.
         */
        part config { port configOut : ConfigurationPort; }
        part mesh { port gridOut : GridPort; }
        part particles { port configIn : ~ConfigurationPort; }
        part boundary_concentration {
            port configIn : ~ConfigurationPort;
            port gridIn : ~GridPort;
        }
        part scalar_scheme { port gridIn : ~GridPort; }
        part solver_transport {
            port configIn : ~ConfigurationPort;
            port gridIn : ~GridPort;
        }
        part time_integration {
            port configIn : ~ConfigurationPort;
            port gridIn : ~GridPort;
        }
        part monitor {
            port configIn : ~ConfigurationPort;
            port gridIn : ~GridPort;
        }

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
    }

    part def MarchView {
        doc /*
         * What the march is given and what it steps: the scenario's timeline
         * and its intervals, the transport solver's class step, and the
         * particle physics it builds
         * for the step's parts. The flow states it is given are
         * FlowStateView's since prompt 117: a FlowState with its convergence
         * record took the view past the renderer's limit.
         */
        part scenarios { port planOut : IntervalPlanPort; }
        part solver_transport { port step : TransportStepPort; }
        part time_integration {
            port planIn : ~IntervalPlanPort;
            port stepClient : ~TransportStepPort;
        }
        part particles;

        interface planToMarch : IntervalPlanContract
            connect scenarios.planOut to time_integration.planIn;
        interface transportToMarch : TransportStepContract
            connect solver_transport.step to time_integration.stepClient;

        dependency marchBuildsParticlePhysics from time_integration to particles;
    }

    part def StepView {
        doc /*
         * How one class step is formed: the particle properties and the face
         * conditions built from them, each handed to the transport solver,
         * with the scenario manager's uses of the two. The shared scalar
         * scheme is SchemeView's: the grid's arrays (prompt 116) took the two
         * past the renderer's limit together.
         */
        part particles { port propertiesOut : ParticlePropertiesPort; }
        part boundary_concentration {
            port propertiesIn : ~ParticlePropertiesPort;
            port conditionsOut : ConcentrationConditionsPort;
        }
        part solver_transport {
            port propertiesIn : ~ParticlePropertiesPort;
            port conditionsIn : ~ConcentrationConditionsPort;
        }
        part scenarios;

        interface propertiesToBoundary : ParticlePropertiesContract
            connect particles.propertiesOut to boundary_concentration.propertiesIn;
        interface propertiesToTransport : ParticlePropertiesContract
            connect particles.propertiesOut to solver_transport.propertiesIn;
        interface conditionsToTransport : ConcentrationConditionsContract
            connect boundary_concentration.conditionsOut to solver_transport.conditionsIn;

        dependency scenariosBuildConcentrationBoundary from scenarios to boundary_concentration;
        dependency scenariosReadParticlePhysics from scenarios to particles;
    }

    part def SchemeView {
        doc /*
         * The shared scalar scheme handed to the transport solver: the face
         * value, the advective flux and the implicit solve (split from
         * StepView, prompt 116).
         */
        part scalar_scheme { port scheme : ScalarSchemePort; }
        part solver_transport { port schemeClient : ~ScalarSchemePort; }

        interface schemeToTransport : ScalarSchemeContract
            connect scalar_scheme.scheme to solver_transport.schemeClient;
    }

    part def RecordsView {
        doc /*
         * What is observed: the fields the monitor reads after each step, the
         * readings it hands back, the arrival maps the run file keeps, and the
         * march's records that carry a step's alerts and budgets (prompt 118).
         * What the run file keeps of the march is RunFileView's: the grid's
         * arrays (prompt 116) took the two past the renderer's limit together.
         */
        part time_integration {
            port fieldsOut : ObservedFieldsPort;
            port sensorIn : ~SensorRecordPort;
        }
        part monitor {
            port fieldsIn : ~ObservedFieldsPort;
            port recordOut : SensorRecordPort;
            port arrivalOut : ArrivalRecordPort;
        }
        part io_manager { port arrivalIn : ~ArrivalRecordPort; }
        part march_records;
        part solver_transport;

        interface fieldsToMonitor : ObservedFieldsContract
            connect time_integration.fieldsOut to monitor.fieldsIn;
        interface monitorToMarch : SensorRecordContract
            connect monitor.recordOut to time_integration.sensorIn;
        interface arrivalToRunFile : ArrivalRecordContract
            connect monitor.arrivalOut to io_manager.arrivalIn;

        dependency marchKeepsItsRecords from time_integration to march_records;
        dependency marchRecordsHoldAlerts from march_records to monitor;
        dependency marchRecordsCopyBudgets from march_records to solver_transport;
    }

    part def RunFileView {
        doc /*
         * What the run file keeps of the march and the budgets (split from
         * RecordsView, prompt 116). The flow states it stores are
         * FlowRecordsView's since prompt 117.
         */
        part solver_transport { port budgetOut : BudgetPort; }
        part time_integration { port recordsOut : TransportRecordsPort; }
        part io_manager {
            port recordsIn : ~TransportRecordsPort;
            port budgetIn : ~BudgetPort;
        }

        interface marchToRunFile : TransportRecordsContract
            connect time_integration.recordsOut to io_manager.recordsIn;
        interface budgetToRunFile : BudgetContract
            connect solver_transport.budgetOut to io_manager.budgetIn;
    }

    part def DecisionView {
        doc /*
         * The decision tools (prompt 112): the record the batch writes and the
         * two that read it, the reference and the page of prompt 113. What the
         * batch is given and what it reads of the other parts is
         * DecisionInputsView's: the grid's arrays (prompt 116) took the two
         * past the renderer's limit together.
         */
        part release_batch { port recordOut : ReleaseRecordPort; }
        part decision_reference { port recordIn : ~ReleaseRecordPort; }
        part decision_page { port recordIn : ~ReleaseRecordPort; }

        interface recordToReference : ReleaseRecordContract
            connect release_batch.recordOut to decision_reference.recordIn;
        interface recordToPage : ReleaseRecordContract
            connect release_batch.recordOut to decision_page.recordIn;

        dependency pageFollowsReference from decision_page to decision_reference;
    }

    part def DecisionInputsView {
        doc /*
         * What the release batch and placement are given, the configuration,
         * the mesh, the layout and the coverage, and what they read of the
         * other parts (split from DecisionView, prompt 116; placement since
         * prompt 118).
         */
        part config { port configOut : ConfigurationPort; }
        part mesh { port gridOut : GridPort; }
        part staggered { port layoutOut : LayoutPort; }
        part boundary_registry { port coverageOut : CoveragePort; }
        part release_batch {
            port configIn : ~ConfigurationPort;
            port gridIn : ~GridPort;
        }
        part placement {
            port configIn : ~ConfigurationPort;
            port gridIn : ~GridPort;
            port layoutIn : ~LayoutPort;
            port coverageIn : ~CoveragePort;
        }
        part monitor;
        part scenarios;
        part io_manager;

        interface configToBatch : ConfigurationContract
            connect config.configOut to release_batch.configIn;
        interface gridToBatch : GridContract
            connect mesh.gridOut to release_batch.gridIn;
        interface configToPlacement : ConfigurationContract
            connect config.configOut to placement.configIn;
        interface gridToPlacement : GridContract
            connect mesh.gridOut to placement.gridIn;
        interface layoutToPlacement : LayoutContract
            connect staggered.layoutOut to placement.layoutIn;
        interface coverageToPlacement : CoverageContract
            connect boundary_registry.coverageOut to placement.coverageIn;

        dependency batchReadsSensorCells from release_batch to monitor;
        dependency batchReadsFlowFingerprint from release_batch to scenarios;
        dependency batchReadsRunFiles from release_batch to io_manager;
        dependency batchReadsTheCandidates from release_batch to placement;
        dependency placementReadsRunFiles from placement to io_manager;
        dependency placementReadsTheChannels from placement to monitor;
        dependency placementReadsFlowFingerprint from placement to scenarios;
    }

    part def FoundationView {
        doc /*
         * The foundation (migration slice 1, prompt 116): what the
         * configuration hands the mesh, the layout and the registry, what the
         * mesh hands the layout, and what the constants, the layout and the
         * registry's coverage hand the transport march's parts.
         */
        part config { port configOut : ConfigurationPort; }
        part constants { port constantsOut : ConstantsPort; }
        part mesh {
            port configIn : ~ConfigurationPort;
            port gridOut : GridPort;
        }
        part staggered {
            port configIn : ~ConfigurationPort;
            port gridIn : ~GridPort;
            port layoutOut : LayoutPort;
        }
        part boundary_registry {
            port configIn : ~ConfigurationPort;
            port coverageOut : CoveragePort;
        }
        part particles { port constantsIn : ~ConstantsPort; }
        part boundary_concentration {
            port layoutIn : ~LayoutPort;
            port coverageIn : ~CoveragePort;
        }
        part solver_transport { port layoutIn : ~LayoutPort; }
        part time_integration { port layoutIn : ~LayoutPort; }

        interface configToMesh : ConfigurationContract
            connect config.configOut to mesh.configIn;
        interface configToStaggered : ConfigurationContract
            connect config.configOut to staggered.configIn;
        interface configToRegistry : ConfigurationContract
            connect config.configOut to boundary_registry.configIn;
        interface gridToStaggered : GridContract
            connect mesh.gridOut to staggered.gridIn;
        interface constantsToParticles : ConstantsContract
            connect constants.constantsOut to particles.constantsIn;
        interface layoutToBoundary : LayoutContract
            connect staggered.layoutOut to boundary_concentration.layoutIn;
        interface layoutToTransport : LayoutContract
            connect staggered.layoutOut to solver_transport.layoutIn;
        interface layoutToMarch : LayoutContract
            connect staggered.layoutOut to time_integration.layoutIn;
        interface coverageToBoundary : CoverageContract
            connect boundary_registry.coverageOut to boundary_concentration.coverageIn;
    }

    part def OutsideInputsView {
        doc /*
         * What the foundation hands the flow solver and the scenario manager,
         * the two parts outside the slices when it landed (the flow solver is
         * modelled since prompt 117), and the registry the scenario manager
         * builds for each interval (prompt 116).
         */
        part config { port configOut : ConfigurationPort; }
        part mesh { port gridOut : GridPort; }
        part staggered { port layoutOut : LayoutPort; }
        part boundary_registry;
        part solver_staggered {
            port configIn : ~ConfigurationPort;
            port gridIn : ~GridPort;
            port layoutIn : ~LayoutPort;
        }
        part scenarios {
            port configIn : ~ConfigurationPort;
            port gridIn : ~GridPort;
        }

        interface configToFlowSolver : ConfigurationContract
            connect config.configOut to solver_staggered.configIn;
        interface gridToFlowSolver : GridContract
            connect mesh.gridOut to solver_staggered.gridIn;
        interface layoutToFlowSolver : LayoutContract
            connect staggered.layoutOut to solver_staggered.layoutIn;
        interface configToScenarios : ConfigurationContract
            connect config.configOut to scenarios.configIn;
        interface gridToScenarios : GridContract
            connect mesh.gridOut to scenarios.gridIn;

        dependency scenariosBuildTheRegistry from scenarios to boundary_registry;
    }

    part def FlowConfigView {
        doc /*
         * The flow solve (prompt 117): every part of it that reads its own keys
         * of the configuration.
         */
        part config { port configOut : ConfigurationPort; }
        part boundary_staggered { port configIn : ~ConfigurationPort; }
        part boundary_vents { port configIn : ~ConfigurationPort; }
        part momentum { port configIn : ~ConfigurationPort; }
        part pressure { port configIn : ~ConfigurationPort; }
        part turbulence { port configIn : ~ConfigurationPort; }
        part forces { port configIn : ~ConfigurationPort; }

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
    }

    part def FlowGridView {
        doc /* The flow solve: every part of it that shapes its arrays on the grid. */
        part mesh { port gridOut : GridPort; }
        part boundary_staggered { port gridIn : ~GridPort; }
        part boundary_vents { port gridIn : ~GridPort; }
        part momentum { port gridIn : ~GridPort; }
        part pressure { port gridIn : ~GridPort; }
        part turbulence { port gridIn : ~GridPort; }
        part forces { port gridIn : ~GridPort; }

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
    }

    part def FlowLayoutView {
        doc /*
         * The flow solve: the layout its parts arrange their arrays by, and
         * the registry's coverage its boundary layers read.
         */
        part staggered { port layoutOut : LayoutPort; }
        part boundary_registry { port coverageOut : CoveragePort; }
        part boundary_staggered {
            port layoutIn : ~LayoutPort;
            port coverageIn : ~CoveragePort;
        }
        part boundary_vents {
            port layoutIn : ~LayoutPort;
            port coverageIn : ~CoveragePort;
        }
        part momentum { port layoutIn : ~LayoutPort; }
        part pressure { port layoutIn : ~LayoutPort; }
        part turbulence {
            port layoutIn : ~LayoutPort;
            port coverageIn : ~CoveragePort;
        }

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
    }

    part def FlowConditionsView {
        doc /*
         * The flow solve: the velocity conditions the vents and the velocity
         * boundary impose, and every part that reads them; the scenario
         * manager's check of the vents and the march's building of the
         * boundary.
         */
        part boundary_vents { port conditionsOut : VelocityConditionsPort; }
        part boundary_staggered {
            port ventsIn : ~VelocityConditionsPort;
            port conditionsOut : VelocityConditionsPort;
        }
        part boundary_concentration { port ventsIn : ~VelocityConditionsPort; }
        part momentum { port conditionsIn : ~VelocityConditionsPort; }
        part pressure { port conditionsIn : ~VelocityConditionsPort; }
        part solver_staggered { port conditionsIn : ~VelocityConditionsPort; }
        part turbulence {
            port conditionsIn : ~VelocityConditionsPort;
            port ventsIn : ~VelocityConditionsPort;
        }
        part scenarios;
        part time_integration;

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

        dependency scenariosCheckTheVents from scenarios to boundary_vents;
        dependency marchBuildsTheVelocityBoundary from time_integration to boundary_staggered;
    }

    part def FlowLoopView {
        doc /*
         * The flow solve's outer loop: the hand-offs inside it, which are
         * dependencies, the turbulence model's state it couples, and the
         * shared scalar scheme the turbulence model steps k and eps with.
         */
        part solver_staggered { port turbulenceIn : ~TurbulenceStatePort; }
        part momentum;
        part pressure;
        part multigrid;
        part stopping;
        part turbulence {
            port schemeClient : ~ScalarSchemePort;
            port turbulenceOut : TurbulenceStatePort;
        }
        part scalar_scheme { port scheme : ScalarSchemePort; }

        interface turbulenceToFlowSolver : TurbulenceStateContract
            connect turbulence.turbulenceOut to solver_staggered.turbulenceIn;
        interface schemeToTurbulence : ScalarSchemeContract
            connect scalar_scheme.scheme to turbulence.schemeClient;

        dependency pressureReadsThePrediction from pressure to momentum;
        dependency pressurePreconditionedByMultigrid from pressure to multigrid;
        dependency flowSolverPredictsMomentum from solver_staggered to momentum;
        dependency flowSolverCorrectsPressure from solver_staggered to pressure;
        dependency flowSolverAsksTheStoppingRule from solver_staggered to stopping;
        dependency schemeBorrowsQuickFaceValues from scalar_scheme to momentum;
    }

    part def FlowStateView {
        doc /*
         * The flow states the march is given, each with its convergence
         * record (split from MarchView, prompt 117), and the wall friction
         * the concentration boundary's deposition reads (prompt 121).
         */
        part solver_staggered { port flowOut : FlowStatePort; }
        part time_integration { port flowIn : ~FlowStatePort; }
        part boundary_concentration { port flowIn : ~FlowStatePort; }

        interface flowToMarch : FlowStateContract
            connect solver_staggered.flowOut to time_integration.flowIn;
        interface flowToBoundary : FlowStateContract
            connect solver_staggered.flowOut to boundary_concentration.flowIn;
    }

    part def FlowRecordsView {
        doc /*
         * What the flow solve hands to be kept: each state with its
         * convergence record to the run file (REQ-V04), and a time-accurate
         * run's obstacle forces to the march that records them.
         */
        part solver_staggered { port flowOut : FlowStatePort; }
        part io_manager { port flowIn : ~FlowStatePort; }
        part forces { port forcesOut : ObstacleForcePort; }
        part time_integration { port forcesIn : ~ObstacleForcePort; }

        interface flowToRunFile : FlowStateContract
            connect solver_staggered.flowOut to io_manager.flowIn;
        interface forcesToMarch : ObstacleForceContract
            connect forces.forcesOut to time_integration.forcesIn;
    }

    /* --- Migration slice 4 (prompt 119) --- */

    part def CoreView {
        doc /*
         * The compiled core and its backend: the backend's calls of the CPU
         * core and the device through the binding, the march's use of the
         * backend, and what the backend reads of the reference's parts.
         */
        part core_backend;
        part cpu_core;
        part device_core;
        part time_integration;
        part boundary_concentration;
        part boundary_staggered;
        part io_manager;
        part march_records;
        part monitor;
        part multigrid;
        part particles;
        part pressure;
        part scenarios;
        part solver_staggered;
        part solver_transport;
        part stopping;
        part turbulence;

        dependency backendCallsTheCpuCore from core_backend to cpu_core;
        dependency backendCallsTheDevice from core_backend to device_core;
        dependency marchRunsOnTheCore from time_integration to core_backend;
        dependency backendReadsConcentrationFaces from core_backend to boundary_concentration;
        dependency backendReadsVelocityBoundary from core_backend to boundary_staggered;
        dependency backendWritesRunFiles from core_backend to io_manager;
        dependency backendSharesMarchRecords from core_backend to march_records;
        dependency backendFeedsTheMonitor from core_backend to monitor;
        dependency backendReadsMultigridConstants from core_backend to multigrid;
        dependency backendBuildsParticlePhysics from core_backend to particles;
        dependency backendReadsPressureCorrector from core_backend to pressure;
        dependency backendRunsTheScenario from core_backend to scenarios;
        dependency backendSolvesTheFlow from core_backend to solver_staggered;
        dependency backendMapsTheBudget from core_backend to solver_transport;
        dependency backendReadsTheStoppingRule from core_backend to stopping;
        dependency backendReadsTheTurbulenceModel from core_backend to turbulence;
    }

    part def CoreInputsView {
        doc /*
         * What the core's backend is given: the configuration, the mesh, the
         * layout and the coverage.
         */
        part config { port configOut : ConfigurationPort; }
        part mesh { port gridOut : GridPort; }
        part staggered { port layoutOut : LayoutPort; }
        part boundary_registry { port coverageOut : CoveragePort; }
        part core_backend {
            port configIn : ~ConfigurationPort;
            port gridIn : ~GridPort;
            port layoutIn : ~LayoutPort;
            port coverageIn : ~CoveragePort;
        }

        interface configToCoreBackend : ConfigurationContract
            connect config.configOut to core_backend.configIn;
        interface gridToCoreBackend : GridContract
            connect mesh.gridOut to core_backend.gridIn;
        interface layoutToCoreBackend : LayoutContract
            connect staggered.layoutOut to core_backend.layoutIn;
        interface coverageToCoreBackend : CoverageContract
            connect boundary_registry.coverageOut to core_backend.coverageIn;
    }

    part def ScriptsView {
        doc /*
         * The scripts that are parts of the system: the scenario runner, the
         * release batch's runner, the page's data and the renderer, and what
         * each reads of the other parts.
         */
        part run_scenario;
        part release_batch_runner;
        part page_data;
        part visual_frames;
        part visualize;
        part core_backend;
        part device_lock;
        part io_manager;
        part monitor;
        part solver_staggered;
        part solver_transport;
        part time_integration;
        part release_batch;
        part decision_reference;
        part placement;
        part scenarios;

        dependency runnerRunsOnTheCore from run_scenario to core_backend;
        dependency runnerHoldsTheDevice from run_scenario to device_lock;
        dependency runnerReadsRunFiles from run_scenario to io_manager;
        dependency runnerReadsAlerts from run_scenario to monitor;
        dependency runnerReadsTransientFailures from run_scenario to solver_staggered;
        dependency runnerReadsConservationBreaches from run_scenario to solver_transport;
        dependency runnerRunsTheMarch from run_scenario to time_integration;
        dependency batchRunnerRunsTheBatch from release_batch_runner to release_batch;
        dependency pageDataReadsTheReference from page_data to decision_reference;
        dependency pageDataReadsTheCandidates from page_data to placement;
        dependency framesReadRunFiles from visual_frames to io_manager;
        dependency framesReadTheChannels from visual_frames to monitor;
        dependency framesReadTheLatency from visual_frames to placement;
        dependency framesReadTheTimeline from visual_frames to scenarios;
        dependency framesReadTheBudgets from visual_frames to solver_transport;
        dependency visualizeDrawsTheFrames from visualize to visual_frames;
    }

    part def ScriptInputsView {
        doc /*
         * What the scripts that are parts are given: the configuration and
         * the mesh. The release record the page's data reads is
         * PageDataView's, which keeps each drawing under the renderer's limit.
         */
        part config { port configOut : ConfigurationPort; }
        part mesh { port gridOut : GridPort; }
        part run_scenario { port configIn : ~ConfigurationPort; }
        part page_data {
            port configIn : ~ConfigurationPort;
            port gridIn : ~GridPort;
        }
        part visual_frames {
            port configIn : ~ConfigurationPort;
            port gridIn : ~GridPort;
        }

        interface configToRunner : ConfigurationContract
            connect config.configOut to run_scenario.configIn;
        interface configToPageData : ConfigurationContract
            connect config.configOut to page_data.configIn;
        interface gridToPageData : GridContract
            connect mesh.gridOut to page_data.gridIn;
        interface configToFrames : ConfigurationContract
            connect config.configOut to visual_frames.configIn;
        interface gridToFrames : GridContract
            connect mesh.gridOut to visual_frames.gridIn;
    }

    part def PageDataView {
        doc /*
         * The release record the page's data reads from the release batch
         * (split from ScriptInputsView, whose drawing it took past the
         * renderer's limit).
         */
        part release_batch { port recordOut : ReleaseRecordPort; }
        part page_data { port recordIn : ~ReleaseRecordPort; }

        interface recordToPageData : ReleaseRecordContract
            connect release_batch.recordOut to page_data.recordIn;
    }

    part def SiteFiguresView {
        doc /*
         * The script that writes the website's figures (prompt 124), and what it
         * reads of the other parts.
         */
        part site_figures;
        part decision_reference;
        part page_data;
        part io_manager;
        part solver_staggered;
        part pressure;
        part boundary_staggered;

        dependency siteFiguresAskTheReference from site_figures to decision_reference;
        dependency siteFiguresReadThePagesRules from site_figures to page_data;
        dependency siteFiguresReadRunFiles from site_figures to io_manager;
        dependency siteFiguresReadTheConvergence from site_figures to solver_staggered;
        dependency siteFiguresScaleTheImbalance from site_figures to pressure;
        dependency siteFiguresBuildTheBoundary from site_figures to boundary_staggered;
    }

    part def SiteFiguresInputsView {
        doc /*
         * What the website's figures are given: the configuration and the mesh.
         * The release record is SiteFiguresRecordView's, which keeps each
         * drawing under the renderer's limit.
         */
        part config { port configOut : ConfigurationPort; }
        part mesh { port gridOut : GridPort; }
        part site_figures {
            port configIn : ~ConfigurationPort;
            port gridIn : ~GridPort;
        }

        interface configToSiteFigures : ConfigurationContract
            connect config.configOut to site_figures.configIn;
        interface gridToSiteFigures : GridContract
            connect mesh.gridOut to site_figures.gridIn;
    }

    part def SiteFiguresRecordView {
        doc /*
         * The release record the website's figures read from the release batch.
         */
        part release_batch { port recordOut : ReleaseRecordPort; }
        part site_figures { port recordIn : ~ReleaseRecordPort; }

        interface recordToSiteFigures : ReleaseRecordContract
            connect release_batch.recordOut to site_figures.recordIn;
    }

    part def QuickEstimateView {
        doc /*
         * The quick estimate of a room state (prompt 126), and what it reads
         * of the other parts.
         */
        part quick_estimate;
        part release_batch;
        part io_manager;
        part scenarios;
        part boundary_vents;
        part boundary_registry;

        dependency quickEstimateReadsTheBatch from quick_estimate to release_batch;
        dependency quickEstimateReadsRunFiles from quick_estimate to io_manager;
        dependency quickEstimateReadsFlowFingerprint from quick_estimate to scenarios;
        dependency quickEstimateFindsTheFans from quick_estimate to boundary_vents;
        dependency quickEstimateBuildsTheRegistry from quick_estimate to boundary_registry;
    }

    part def QuickEstimateInputsView {
        doc /*
         * What the quick estimate is given: the configuration and the mesh.
         */
        part config { port configOut : ConfigurationPort; }
        part mesh { port gridOut : GridPort; }
        part quick_estimate {
            port configIn : ~ConfigurationPort;
            port gridIn : ~GridPort;
        }

        interface configToQuickEstimate : ConfigurationContract
            connect config.configOut to quick_estimate.configIn;
        interface gridToQuickEstimate : GridContract
            connect mesh.gridOut to quick_estimate.gridIn;
    }

    part def SiteDataView {
        doc /*
         * The script that writes a room's data file for the website (prompt
         * 126), and what it reads of the other parts.
         */
        part site_data;
        part decision_reference;
        part page_data;
        part site_figures;
        part io_manager;

        dependency siteDataAsksTheReference from site_data to decision_reference;
        dependency siteDataReadsThePagesRules from site_data to page_data;
        dependency siteDataReadsAsTheFigures from site_data to site_figures;
        dependency siteDataReadsRunFiles from site_data to io_manager;
    }

    part def SiteDataInputsView {
        doc /*
         * What a room's data file is given: the configuration and the mesh. The
         * release record is SiteDataRecordView's, which keeps each drawing
         * under the renderer's limit.
         */
        part config { port configOut : ConfigurationPort; }
        part mesh { port gridOut : GridPort; }
        part site_data {
            port configIn : ~ConfigurationPort;
            port gridIn : ~GridPort;
        }

        interface configToSiteData : ConfigurationContract
            connect config.configOut to site_data.configIn;
        interface gridToSiteData : GridContract
            connect mesh.gridOut to site_data.gridIn;
    }

    part def SiteDataRecordView {
        doc /*
         * The release record a room's data file reads from the release batch.
         */
        part release_batch { port recordOut : ReleaseRecordPort; }
        part site_data { port recordIn : ~ReleaseRecordPort; }

        interface recordToSiteData : ReleaseRecordContract
            connect release_batch.recordOut to site_data.recordIn;
    }

    part def RoomStatesView {
        doc /*
         * The script that takes a list of room states to their estimates
         * (prompt 126), and what it reads of the other parts.
         */
        part room_states;
        part quick_estimate;
        part release_batch;
        part io_manager;
        part scenarios;
        part solver_staggered;

        dependency roomStatesRunTheEstimate from room_states to quick_estimate;
        dependency roomStatesReleaseAsTheBatch from room_states to release_batch;
        dependency roomStatesReadRunFiles from room_states to io_manager;
        dependency roomStatesReadFlowFingerprint from room_states to scenarios;
        dependency roomStatesReadTheCheckpoint from room_states to solver_staggered;
    }

    part def RoomStatesInputsView {
        doc /*
         * What the room states' script is given: the configuration and the mesh.
         */
        part config { port configOut : ConfigurationPort; }
        part mesh { port gridOut : GridPort; }
        part room_states {
            port configIn : ~ConfigurationPort;
            port gridIn : ~GridPort;
        }

        interface configToRoomStates : ConfigurationContract
            connect config.configOut to room_states.configIn;
        interface gridToRoomStates : GridContract
            connect mesh.gridOut to room_states.gridIn;
    }
}
