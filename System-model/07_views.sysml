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
         * What the march is given and what it steps: the flow states and the
         * intervals, the transport solver's class step, and the particle
         * physics it builds for the step's parts.
         */
        part solver_staggered { port flowOut : FlowStatePort; }
        part scenarios { port planOut : IntervalPlanPort; }
        part solver_transport { port step : TransportStepPort; }
        part time_integration {
            port flowIn : ~FlowStatePort;
            port planIn : ~IntervalPlanPort;
            port stepClient : ~TransportStepPort;
        }
        part particles;

        interface flowToMarch : FlowStateContract
            connect solver_staggered.flowOut to time_integration.flowIn;
        interface planToMarch : IntervalPlanContract
            connect scenarios.planOut to time_integration.planIn;
        interface transportToMarch : TransportStepContract
            connect solver_transport.step to time_integration.stepClient;

        dependency marchBuildsParticlePhysics from time_integration to particles;
    }

    part def StepView {
        doc /*
         * How one class step is formed: the particle properties, the face
         * conditions built from them and the shared scalar scheme, each
         * handed to the transport solver, with the scenario manager's uses of
         * the first two.
         */
        part particles { port propertiesOut : ParticlePropertiesPort; }
        part boundary_concentration {
            port propertiesIn : ~ParticlePropertiesPort;
            port conditionsOut : ConcentrationConditionsPort;
        }
        part scalar_scheme { port scheme : ScalarSchemePort; }
        part solver_transport {
            port propertiesIn : ~ParticlePropertiesPort;
            port conditionsIn : ~ConcentrationConditionsPort;
            port schemeClient : ~ScalarSchemePort;
        }
        part scenarios;

        interface propertiesToBoundary : ParticlePropertiesContract
            connect particles.propertiesOut to boundary_concentration.propertiesIn;
        interface propertiesToTransport : ParticlePropertiesContract
            connect particles.propertiesOut to solver_transport.propertiesIn;
        interface conditionsToTransport : ConcentrationConditionsContract
            connect boundary_concentration.conditionsOut to solver_transport.conditionsIn;
        interface schemeToTransport : ScalarSchemeContract
            connect scalar_scheme.scheme to solver_transport.schemeClient;

        dependency scenariosBuildConcentrationBoundary from scenarios to boundary_concentration;
        dependency scenariosReadParticlePhysics from scenarios to particles;
    }

    part def RecordsView {
        doc /*
         * What is recorded: the fields the monitor reads after each step, the
         * readings it hands back, and what the run file keeps of the march, the
         * budgets and the arrival maps, with the flow states it stores.
         */
        part solver_transport { port budgetOut : BudgetPort; }
        part time_integration {
            port fieldsOut : ObservedFieldsPort;
            port sensorIn : ~SensorRecordPort;
            port recordsOut : TransportRecordsPort;
        }
        part monitor {
            port fieldsIn : ~ObservedFieldsPort;
            port recordOut : SensorRecordPort;
            port arrivalOut : ArrivalRecordPort;
        }
        part io_manager {
            port recordsIn : ~TransportRecordsPort;
            port budgetIn : ~BudgetPort;
            port arrivalIn : ~ArrivalRecordPort;
        }
        part solver_staggered;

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

        dependency runFileStoresFlowStates from io_manager to solver_staggered;
    }

    part def DecisionView {
        doc /*
         * The decision tools (prompt 112): what the batch is given, the record
         * it writes and the two that read it, the reference and the page of
         * prompt 113, with what the batch reads of the other parts.
         */
        part config { port configOut : ConfigurationPort; }
        part mesh { port gridOut : GridPort; }
        part release_batch {
            port configIn : ~ConfigurationPort;
            port gridIn : ~GridPort;
            port recordOut : ReleaseRecordPort;
        }
        part decision_reference { port recordIn : ~ReleaseRecordPort; }
        part decision_page { port recordIn : ~ReleaseRecordPort; }
        part monitor;
        part scenarios;
        part io_manager;

        interface configToBatch : ConfigurationContract
            connect config.configOut to release_batch.configIn;
        interface gridToBatch : GridContract
            connect mesh.gridOut to release_batch.gridIn;
        interface recordToReference : ReleaseRecordContract
            connect release_batch.recordOut to decision_reference.recordIn;
        interface recordToPage : ReleaseRecordContract
            connect release_batch.recordOut to decision_page.recordIn;

        dependency batchReadsSensorCells from release_batch to monitor;
        dependency batchReadsFlowFingerprint from release_batch to scenarios;
        dependency batchReadsRunFiles from release_batch to io_manager;
        dependency pageFollowsReference from decision_page to decision_reference;
    }
}
