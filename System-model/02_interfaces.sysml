package CFD_Interfaces {
    doc /*
     * The data contracts of the slices that have landed (ADR-019 B, F and G):
     * the transport march, the decision tools' record, the foundation (the
     * configuration, the constants, the mesh, the staggered layout and the
     * boundary registry) and the flow solve (the velocity boundary, the
     * vents, the momentum predictor, the pressure correction and its
     * multigrid, the outer loop, the stopping rule, the turbulence model and
     * the obstacle forces, prompt 117), and operating the room (the
     * scenario's timeline, sensor placement and its scores, the march's
     * records and the device's lock, prompt 118). The items that cross
     * between their parts, the ports that carry them and the interfaces that
     * pair a provider with a consumer.
     *
     * An item is a contract, not a signature. It carries what a consumer
     * relies on: an array's shape in terms of the grid, its element type, its
     * layout, its unit from the SI library, and the constraints on its values.
     * What a function is called and what arguments it takes stay in the code.
     * An item marked `constant` where it flows is read-only to its consumer:
     * the consumer reads it and never writes it.
     */

    private import ScalarValues::*;
    private import ISQ::*;
    private import SI::*;
    private import MeasurementReferences::*;
    private import CFD_Types::*;

    /* --- The grid, and the base every array specializes --- */

    item def Grid {
        doc /*
         * The structured mesh a run is solved on (src/mesh.py): nx cells along
         * x and ny along y, each cell FLUID, SOLID or BOUNDARY. A SOLID cell is
         * an obstacle's; the BOUNDARY ring is the outermost cells, which hold
         * air. Per axis: the face coordinates, with the domain's extent exact at
         * the last face; the cell centres and widths; the face-to-centre
         * distances a diffusive flux divides by; and the stretching, uniform,
         * clustered toward both walls, or between breakpoints (REQ-S11). It
         * holds no field value.
         */
        attribute nx : Natural;
        attribute ny : Natural;
        item x : XFaceLengths {
            doc /* The face coordinates along x, metres: x[0] is 0 and x[nx] the room's width. */
        }
        item y : YFaceLengths {
            doc /* The face coordinates along y, metres: y[0] is 0 and y[ny] the room's height. */
        }
        item xc : XCellLengths {
            doc /* The cell centres along x, metres, each the midpoint of its two faces. */
        }
        item yc : YCellLengths {
            doc /* The cell centres along y, metres, each the midpoint of its two faces. */
        }
        item dx_cell : XCellLengths {
            doc /* The cell widths along x, metres: x[i + 1] - x[i]. */
        }
        item dy_cell : YCellLengths {
            doc /* The cell heights along y, metres: y[j + 1] - y[j]. */
        }
        item dx_face : XFaceLengths {
            doc /*
             * The centre-to-centre distance at each vertical face, metres; at the
             * two boundary faces the distance from the wall to the first centre.
             */
        }
        item dy_face : YFaceLengths {
            doc /* The same at each horizontal face. */
        }
        item cell_type : CellClassification {
            doc /* Each cell's class: FLUID 0, SOLID 1, BOUNDARY 2. */
        }
        attribute dx : LengthValue {
            doc /* The uniform spacing, the width over nx; the mean spacing on a stretched axis, and no stencil length there. */
        }
        attribute dy : LengthValue {
            doc /* The same along y. */
        }
        attribute stretch_ratio_x : Real {
            doc /* The effective geometric ratio along x: 1 when uniform; with breakpoints, the largest ratio between two neighbouring widths. */
        }
        attribute stretch_ratio_y : Real {
            doc /* The same along y. */
        }
        attribute min_spacing_x : LengthValue {
            doc /* The effective wall-adjacent width along x; with breakpoints, the smallest width. */
        }
        attribute min_spacing_y : LengthValue {
            doc /* The same along y. */
        }
        attribute is_uniform : Boolean {
            doc /* True when both axes have the ratio 1 and neither has breakpoints. */
        }
        assert constraint atLeastOneCell {
            doc /* nx and ny are both at least 1. */
            nx >= 1 and ny >= 1
        }
        assert constraint extentExactAtTheLastFace {
            doc /*
             * The first face of each axis is at 0 and the last at the room's
             * width or height exactly, not to within accumulated rounding.
             */
        }
        assert constraint centresAreFaceMidpoints {
            doc /*
             * Every cell centre is the midpoint of its two faces, so a face value
             * averaged from its two centres, or a centre value from its two
             * faces, is second-order accurate on any mesh of the module; the
             * staggered layout's face-to-centre average depends on it.
             */
        }
        assert constraint stretchingPerAxis {
            doc /*
             * Each axis is uniform, clustered toward both walls by a geometric
             * ratio mirrored about its midpoint (the ratio or the wall-adjacent
             * width given, the other derived from the cell count), or clustered
             * between breakpoints, whose faces the loader derives and the mesh
             * takes as they are, each breakpoint a face and never the uniform
             * path. An axis at the ratio 1 without breakpoints is the uniform
             * construction bit for bit.
             */
        }
        assert constraint obstacleRule {
            doc /*
             * A cell is SOLID when its centre lies in an obstacle's bounds, to
             * within OBSTACLE_EDGE_TOLERANCE (1e-9) of the cell's width on each
             * edge, so an edge drawn through a centre does not depend on the
             * centre's last ulp. This one rule gives the cells an obstacle makes
             * SOLID, which the cell classification and the vents' faces both read.
             */
        }
        assert constraint boundaryRing {
            doc /* The outermost cells that are not SOLID are BOUNDARY. */
        }
    }

    item def XFaceLengths :> FieldArray {
        doc /* A length at each face along x, metres: shape [nx + 1]. */
        attribute :>> dims = grid.nx + 1;
        attribute :>> dtype = DType::float64;
        attribute :>> unit : LengthUnit = m;
    }

    item def YFaceLengths :> FieldArray {
        doc /* A length at each face along y, metres: shape [ny + 1]. */
        attribute :>> dims = grid.ny + 1;
        attribute :>> dtype = DType::float64;
        attribute :>> unit : LengthUnit = m;
    }

    item def XCellLengths :> FieldArray {
        doc /* A length for each cell along x, metres: shape [nx]. */
        attribute :>> dims = grid.nx;
        attribute :>> dtype = DType::float64;
        attribute :>> unit : LengthUnit = m;
    }

    item def YCellLengths :> FieldArray {
        doc /* A length for each cell along y, metres: shape [ny]. */
        attribute :>> dims = grid.ny;
        attribute :>> dtype = DType::float64;
        attribute :>> unit : LengthUnit = m;
    }

    item def CellClassification :> FieldArray {
        doc /* A class per cell, FLUID 0, SOLID 1 or BOUNDARY 2: shape [ny, nx], int32. */
        attribute :>> dims = (grid.ny, grid.nx);
        attribute :>> dtype = DType::int32;
        attribute :>> unit : DimensionOneUnit = one;
    }

    abstract item def FieldArray {
        doc /*
         * A NumPy array that crosses between two parts. The cross-cutting
         * concerns of docs/SYSTEM.md section 3.3 are held here, so that every
         * array item carries them: the layout is bound and no specialization
         * can state another, and each concrete array states its shape, its
         * element type and its unit.
         */
        ref item grid : Grid;
        attribute dims : Natural[1..*] ordered nonunique;
        attribute dtype : DType;
        attribute layout : Layout = Layout::rowMajorContiguous;
        attribute unit : MeasurementUnit;
        assert constraint siUnits {
            doc /*
             * SI throughout: metres, seconds, kilograms, pascals. No CGS, no
             * imperial unit and no implicit conversion; every value in the
             * configuration is SI.
             */
        }
        assert constraint coordinateSystem {
            doc /*
             * The origin is the bottom-left of the domain. x increases left to
             * right with the last index i, y bottom to top with the index j
             * before it, and gravity acts in -y. The same in the mesh, the
             * boundaries, the solvers and the visualisation.
             */
        }
    }

    abstract item def CellField :> FieldArray {
        doc /*
         * A field with one value per cell: shape [ny, nx], row-major,
         * contiguous, float64 (SYSTEM.md 3.3, array conventions). Every module
         * that makes, passes or receives a field array follows it.
         */
        attribute :>> dims = (grid.ny, grid.nx);
        attribute :>> dtype = DType::float64;
    }

    abstract item def UFaceArray :> FieldArray {
        doc /* One value per vertical face, where u is stored: shape [ny, nx + 1]. */
        attribute :>> dims = (grid.ny, grid.nx + 1);
    }

    abstract item def VFaceArray :> FieldArray {
        doc /* One value per horizontal face, where v is stored: shape [ny + 1, nx]. */
        attribute :>> dims = (grid.ny + 1, grid.nx);
    }

    /* --- The arrays, by where they sit and what quantity they hold --- */

    item def UFaceSpeed :> UFaceArray {
        doc /* A speed on each vertical face, positive in +x. */
        attribute :>> dtype = DType::float64;
        attribute :>> unit : SpeedUnit = SI::'m/s';
    }

    item def VFaceSpeed :> VFaceArray {
        doc /* A speed on each horizontal face, positive in +y. */
        attribute :>> dtype = DType::float64;
        attribute :>> unit : SpeedUnit = SI::'m/s';
    }

    item def UFaceConcentration :> UFaceArray {
        doc /* A number concentration on each vertical face, particles per cubic metre. */
        attribute :>> dtype = DType::float64;
        attribute :>> unit : ParticleConcentrationUnit = m^-3;
    }

    item def VFaceConcentration :> VFaceArray {
        doc /* A number concentration on each horizontal face, particles per cubic metre. */
        attribute :>> dtype = DType::float64;
        attribute :>> unit : ParticleConcentrationUnit = m^-3;
    }

    item def UFaceCode :> UFaceArray {
        doc /* A small integer code on each vertical face. */
        attribute :>> dtype = DType::int32;
        attribute :>> unit : DimensionOneUnit = one;
    }

    item def VFaceCode :> VFaceArray {
        doc /* A small integer code on each horizontal face. */
        attribute :>> dtype = DType::int32;
        attribute :>> unit : DimensionOneUnit = one;
    }

    item def UFaceMask :> UFaceArray {
        doc /* A true or false mark on each vertical face. */
        attribute :>> dtype = DType::bool8;
        attribute :>> unit : DimensionOneUnit = one;
    }

    item def VFaceMask :> VFaceArray {
        doc /* A true or false mark on each horizontal face. */
        attribute :>> dtype = DType::bool8;
        attribute :>> unit : DimensionOneUnit = one;
    }

    item def UFaceVolumeRate :> UFaceArray {
        doc /*
         * A volume rate per metre of depth on each vertical face, square metres
         * per second: a face's volume flux (its velocity times its length), or
         * a diffusive conductance (a diffusivity times the face's length over
         * the distance between the two cell centres).
         */
        attribute :>> dtype = DType::float64;
        attribute :>> unit = m^2/s;
    }

    item def VFaceVolumeRate :> VFaceArray {
        doc /* The same on each horizontal face. */
        attribute :>> dtype = DType::float64;
        attribute :>> unit = m^2/s;
    }

    item def UFaceParticleRate :> UFaceArray {
        doc /* Particles per second per metre of depth through each vertical face. */
        attribute :>> dtype = DType::float64;
        attribute :>> unit = m^-1/s;
    }

    item def VFaceParticleRate :> VFaceArray {
        doc /* Particles per second per metre of depth through each horizontal face. */
        attribute :>> dtype = DType::float64;
        attribute :>> unit = m^-1/s;
    }

    item def CellVolumeRate :> CellField {
        doc /* A volume rate per metre of depth in each cell, square metres per second. */
        attribute :>> unit = m^2/s;
    }

    /* --- The foundation: the layout, the edges' inputs and their coverage --- */

    item def StaggeredLayout {
        doc /*
         * The arrangement of the fields on the grid (src/staggered.py): u on
         * the vertical faces [ny, nx + 1], v on the horizontal faces
         * [ny + 1, nx], pressure and every scalar at the cell centres [ny, nx],
         * float64, row-major contiguous. This item is the 2D design constraint
         * REQ-S07: the staggered (MAC) arrangement of this implementation, not
         * a property a 3D mesh must share. FaceVelocities specialises it.
         */
        item u : UFaceArray {
            doc /*
             * On the vertical faces: u[j, i] sits at (x[i], yc[j]); u[j, 0] and
             * u[j, nx] are on the left and right domain boundaries.
             */
        }
        item v : VFaceArray {
            doc /*
             * On the horizontal faces: v[j, i] sits at (xc[i], y[j]); v[0, i] and
             * v[ny, i] are on the bottom and top domain boundaries.
             */
        }
        item centred : CellField[0..*] {
            doc /* Pressure and every scalar, at the cell centres (xc[i], yc[j]). */
        }
        assert constraint float64RowMajor {
            doc /*
             * Every array is float64, row-major and contiguous; a freshly
             * allocated set is zero.
             */
        }
        assert constraint onePairOneMesh {
            doc /*
             * A u and a v are a staggered pair only when their shapes describe
             * one mesh: u [ny, nx + 1] with v [ny + 1, nx]. Any other pair is
             * refused.
             */
        }
        assert constraint centreAverage {
            doc /*
             * A face field is averaged to the centres by the plain mean of a
             * cell's two faces, u_c[j, i] = (u[j, i] + u[j, i + 1]) / 2 and
             * v_c[j, i] = (v[j, i] + v[j + 1, i]) / 2, with no width weighting:
             * the centres are face midpoints (Grid), so the mean is second order
             * on any mesh and reproduces a field linear in the coordinate.
             */
        }
        assert constraint noDiscretisation {
            doc /* The layout computes no flux, gradient or coefficient. */
        }
    }

    item def EdgeCoordinates :> FieldArray {
        doc /* A position along a domain edge or an obstacle face for each of its faces, metres. */
        attribute faces : Natural;
        attribute :>> dims = faces;
        attribute :>> dtype = DType::float64;
        attribute :>> unit : LengthUnit = m;
    }

    item def EdgeSolidMask :> FieldArray {
        doc /* A true or false mark for each face of a domain edge: the cell behind it is SOLID. */
        attribute faces : Natural;
        attribute :>> dims = faces;
        attribute :>> dtype = DType::bool8;
        attribute :>> unit : DimensionOneUnit = one;
    }

    item def EdgeCellInputs {
        doc /*
         * The edge-cell inputs of one domain edge (src/staggered.py,
         * edge_cell_inputs): the cell-centre coordinates along the edge in the
         * storage order of its faces (xc on the bottom and top edges, yc on the
         * left and right) and, for each, whether the cell behind the face is
         * SOLID. Derived once from the grid, so that every boundary layer asks
         * the registry the same question and none can disagree about which
         * faces an edge has or which of them sit behind an obstacle
         * (REQ-S12.1). An obstacle face's counterpart (obstacle_face_inputs)
         * gives the faces between the obstacle's cells and a cell that is not
         * SOLID on that side, in order along the face, never a domain-edge
         * face, with their coordinates and widths; every vent layer reads a
         * vent's faces from it.
         */
        item coordinates : EdgeCoordinates;
        item solid : EdgeSolidMask;
        assert constraint inFaceOrder {
            doc /*
             * Entry k sits behind the k-th face of its edge: row 0 for the
             * bottom edge, row ny - 1 for the top, column 0 for the left and
             * column nx - 1 for the right.
             */
        }
        assert constraint readOnly {
            doc /* The arrays are read, never written, by the layers that take them. */
        }
    }

    item def EdgeCoverage {
        doc /*
         * For each face along a domain edge or an obstacle face
         * (src/boundary_registry.py): the segment that covers it, the first
         * covering one in configuration order, its condition (type, prescribed
         * normal and tangential velocity), a wall where none covers it, and a
         * wall behind a SOLID cell. Read-only. The one derivation every boundary
         * layer reads (REQ-S12.1).
         */
        attribute segment : String[0..1] {
            doc /* The covering segment's name; none where no segment covers the face or the cell behind it is SOLID. */
        }
        attribute conditionType : String {
            doc /* wall, velocity_inlet, pressure_outlet or fixed_flow_outlet. */
        }
        attribute uPrescribed : SpeedValue {
            doc /* The prescribed velocity's x component at the face; with vPrescribed, the normal and the tangential component along the edge's axes. */
        }
        attribute vPrescribed : SpeedValue {
            doc /* Its y component. */
        }
        attribute solid : Boolean {
            doc /*
             * The cell behind the face is SOLID: the face bounds the obstacle,
             * a wall to the velocity layer and no face at all to the scalar
             * layer.
             */
        }
        assert constraint firstCoveringSegment {
            doc /*
             * A segment covers a point when it sits on the same edge and the
             * point's coordinate along the edge lies in [start, end], inclusive
             * at both ends; the first covering segment in configuration order
             * wins.
             */
        }
        assert constraint wallWhereUncovered {
            doc /* A point no segment covers is a no-slip wall with no segment. */
        }
        assert constraint wallBehindSolid {
            doc /*
             * A point whose cell behind is SOLID is a no-slip wall with no
             * segment, whatever segment the configuration puts there.
             */
        }
        assert constraint prescribedVelocity {
            doc /*
             * A velocity inlet with explicit components takes them, a missing
             * one read as zero; otherwise its magnitude is decomposed normal to
             * the edge, pointing into the domain. A wall and a pressure outlet
             * prescribe no velocity. A fixed-flow outlet carries its stated
             * velocity outward and zero tangentially, or zero when it states
             * none: the share of such a segment is the velocity layer's to
             * resolve.
             */
        }
        assert constraint ventsOnTheirRoomEdge {
            doc /*
             * On an obstacle face the same rules hold for the vents of that face
             * of that obstacle, and a vent's condition is the one its segment
             * prescribes on the domain edge the face plays to the room
             * (ROOM_EDGE_OF_FACE: an obstacle's top face plays the bottom edge),
             * so the sign of a vent's velocity follows that table.
             */
        }
        assert constraint readOnly {
            doc /* Frozen: a layer reads it and never writes it. */
        }
    }

    /* --- The items of the march --- */

    item def FaceVelocities :> StaggeredLayout {
        doc /*
         * The face velocities of a flow state on their staggered storage
         * locations (REQ-S13), which the transport solver advects with: the
         * fluxes continuity was enforced on, not a reconstruction from the cell
         * means.
         */
        item :>> u : UFaceSpeed;
        item :>> v : VFaceSpeed;
        assert constraint readOnlyCopies {
            doc /*
             * Both arrays are read-only, contiguous copies that own their data:
             * a read-only view of an array its owner could still write is not
             * one.
             */
        }
        assert constraint finite {
            doc /* Every value is finite. */
        }
        assert constraint imbalanceBounded {
            doc /*
             * When the flow solve stopped by its error-estimate rule, each
             * cell's mass imbalance on these faces and the signed sum over the
             * domain are within REQ-S04's tolerances, which is what bounds the
             * drift of a uniform concentration (REQ-T11).
             */
        }
    }

    item def WallFriction {
        doc /*
         * Per wall face, the friction velocity the flow's wall treatment gives
         * at the stop, m/s.
         */
    }

    item def FaceDrift {
        doc /*
         * A per-class drift velocity from an external force (REQ-T06, ADR-007),
         * shaped as the face velocities are. Absent in v1, which reads as zero.
         */
        item u : UFaceSpeed;
        item v : VFaceSpeed;
        assert constraint finite {
            doc /* Every value is finite. */
        }
    }

    item def ClassField :> CellField {
        doc /*
         * The number concentration of one particle size class at the cell
         * centres, particles per cubic metre.
         */
        attribute :>> unit : ParticleConcentrationUnit = m^-3;
        assert constraint nonNegative {
            doc /* No value is below zero, at any cell and any step (REQ-T12). */
        }
        assert constraint finite {
            doc /* Every value is finite. */
        }
        assert constraint zeroInSolid {
            doc /* A SOLID cell holds zero after every step. */
        }
    }

    item def SourceRate :> CellField {
        doc /*
         * The rate at which a release adds particles of one class, particles
         * per cubic metre per second, constant over an interval. A class with
         * no active source has none, which is the step without the term.
         */
        attribute :>> unit = m^-3/s;
        assert constraint nonNegative {
            doc /* No value is below zero. */
        }
        assert constraint noneInSolid {
            doc /* No SOLID cell holds a source. */
        }
        assert constraint finite {
            doc /* Every value is finite. */
        }
    }

    item def EddyViscosity :> CellField {
        doc /*
         * The kinematic eddy viscosity nu_t of a flow state at the cell
         * centres, square metres per second. Absent for a laminar flow state,
         * which is the laminar step bit for bit (REQ-S16).
         */
        attribute :>> unit = m^2/s;
        assert constraint nonNegativeInAir {
            doc /* Non-negative and finite in every cell that is not SOLID; a SOLID cell's value is not read. */
        }
    }

    item def ParticleProperties {
        doc /*
         * The transport properties of each particle size class
         * (src/particles.py), one value per class, from the configured sizes
         * and fluid properties.
         */
        attribute classes : Natural;
        attribute settlingVelocity : SpeedValue[1..*];
        attribute diffusionCoefficient : DiffusionCoefficientValue[1..*];
        attribute depositionVelocity : SpeedValue[1..*];
        attribute hepaEfficiency : Real[1..*];
        assert constraint settlingPositiveDownward {
            doc /*
             * A settling velocity is in metres per second, positive downward
             * (Stokes drag with the Cunningham slip correction, REQ-T03).
             */
        }
        assert constraint diffusionPositive {
            doc /* A Brownian diffusion coefficient is positive, square metres per second (REQ-T04). */
        }
        assert constraint depositionNonNegative {
            doc /*
             * A deposition velocity is non-negative, by surface: floor, ceiling
             * or wall. The floor's value includes settling, which the transport
             * solver must not add again (ADR-011 D, REQ-T09).
             */
        }
        assert constraint efficiencyIsAFraction {
            doc /* A HEPA collection efficiency lies between 0 and 1 (REQ-T10). */
        }
    }

    item def Recirculation {
        doc /*
         * One discharge vent that returns what its intake draws, for one
         * class (ADR-014 J): the two vents' faces and the fraction passed.
         */
        item intake_u : UFaceMask;
        item intake_v : VFaceMask;
        item discharge_u : UFaceMask;
        item discharge_v : VFaceMask;
        attribute passed : Real;
        assert constraint passedIsAFraction {
            doc /* One less the class's HEPA efficiency when the discharge is filtered, else one. */
            passed >= 0.0 and passed <= 1.0
        }
    }

    item def ConcentrationFaces {
        doc /*
         * The scalar conditions of one particle class on every staggered face
         * (src/boundary_concentration.py, ADR-011 E): data the transport solver
         * applies. The boundary layer imposes nothing itself and reads no
         * concentration field.
         */
        item inflow_u : UFaceConcentration;
        item inflow_v : VFaceConcentration;
        item deposition_u : UFaceSpeed;
        item deposition_v : VFaceSpeed;
        item surface_u : UFaceCode;
        item surface_v : VFaceCode;
        item settling_v : VFaceMask;
        item vent_u : UFaceMask[0..1];
        item vent_v : VFaceMask[0..1];
        item recirculation : Recirculation[0..*];
        assert constraint readOnly {
            doc /* Every array is read-only. */
        }
        assert constraint inflowNonNegative {
            doc /*
             * An inflow value is the concentration an inward flux carries:
             * finite, non-negative, and zero except at an inlet or a discharge
             * vent with a configured concentration.
             */
        }
        assert constraint depositionNonNegative {
            doc /*
             * A deposition velocity is finite and non-negative: the class's
             * value for the face's surface at every wall face, domain and
             * SOLID-adjacent, and zero elsewhere and on a surface named none.
             */
        }
        assert constraint surfaceCodes {
            doc /*
             * A surface code is 0 (none), 1 (floor), 2 (ceiling) or 3 (wall):
             * the surface a depositing face is booked to in the budget.
             */
        }
        assert constraint settlingBetweenAirCells {
            doc /*
             * settling_v is true exactly on the horizontal faces between two
             * cells that are not SOLID, so never on the domain's top or bottom
             * faces. There is no settling_u: settling acts in -y.
             */
        }
        assert constraint ventsDoNotDeposit {
            doc /*
             * A vent face bounds a SOLID cell and carries a flux; its surface
             * code is 0. Absent vent masks mean no vent.
             */
        }
    }

    item def MassBudget {
        doc /*
         * The particle count of one class as the transport solver books it
         * (ADR-011 F, ADR-016), every term in particles per metre of depth.
         * The deposited terms are cumulative by surface; inflow and outflow
         * count the domain faces and the vent faces.
         */
        attribute unit : MeasurementUnit = m^-1;
        attribute initial : Real[0..1];
        attribute inflow : Real;
        attribute outflow : Real;
        attribute source : Real;
        attribute deposited_floor : Real;
        attribute deposited_ceiling : Real;
        attribute deposited_wall : Real;
        attribute deposited_obstacle : Real;
        attribute current : Real[0..1];
        attribute leftover : Real[0..1];
        assert constraint closesToRounding {
            doc /*
             * initial + inflow + source - outflow - deposited - leftover -
             * current is zero to rounding once every term is booked.
             */
        }
        assert constraint writtenByTheSolverOnly {
            doc /*
             * Only the transport solver writes the terms, in the step that
             * moves the particles; a restart hands back the totals its
             * checkpoint carried and the solver books onto them.
             */
        }
        assert constraint leftoverWithinTheLimit {
            doc /*
             * The accumulated leftover of the implicit solve stays below
             * transport.conservation_limit times the particles supplied
             * (REQ-T05). An unknown leftover marks a budget read from a run
             * file written before the term was booked.
             */
        }
    }

    item def StableStep {
        doc /*
         * The largest time step the explicit advection may take on a face
         * field, in seconds (REQ-N01): transport.cfl_number over the largest,
         * over the cells that are not SOLID, of the sum of the two directional
         * rates, with the class's settling and any drift in the face
         * velocities. Infinite when nothing moves.
         */
        attribute seconds : DurationValue;
        assert constraint positive {
            doc /* Above zero. */
        }
    }

    item def TimeStep {
        doc /* The step one call advances a class by, in seconds. */
        attribute seconds : DurationValue;
        assert constraint withinTheStableStep {
            doc /* Finite, above zero and no larger than the stable step of the same faces (REQ-N01). */
        }
    }

    item def ImplicitResult {
        doc /*
         * What the implicit solve of diffusion and the deposition sink returns
         * (src/scalar_scheme.py): the field, how the solve ended and its
         * leftover.
         */
        item field : ClassField;
        attribute iterations : Natural;
        attribute converged : Boolean;
        attribute leftover : Real;
        assert constraint keepsTheSign {
            doc /*
             * A non-negative starting field gives a non-negative field at any
             * step, and at the sweep cap.
             */
        }
        assert constraint leftoverIsTheResidualSum {
            doc /*
             * The leftover is the step times the sum over the cells of the
             * returned field's residual, zero in SOLID cells: what the
             * unfinished solve took from the total beyond the sink (ADR-016).
             */
        }
        assert constraint convergedMeansTheWholeStop {
            doc /*
             * converged is true only when the largest residual met the
             * tolerance and, where a bound was given, the leftover is within
             * it.
             */
        }
    }

    item def AdvectiveFlux {
        doc /*
         * The particles each face carries per second per metre of depth: the
         * face's volume flux times a face concentration, the limited QUICK
         * value between two cells (REQ-T12).
         */
        item u : UFaceParticleRate;
        item v : VFaceParticleRate;
        assert constraint boundedFaceValue {
            doc /*
             * The face concentration lies between the values of the two cells
             * the face separates, and equals the upstream cell's where the
             * downstream difference is zero, so a uniform field takes its own
             * value on every face.
             */
        }
        assert constraint boundaryFaceValue {
            doc /*
             * At a domain face the value is the inflow concentration where the
             * flux enters and the adjacent cell's where it leaves; a far node
             * in a SOLID cell reads as the upstream value.
             */
        }
    }

    item def SchemeInputs {
        doc /*
         * What the transport solver forms and hands the shared scalar scheme
         * for one class and one step: the face volume fluxes with the flux of
         * every face that carries none set to zero, the face conductances of
         * diffusion, and the deposition sink.
         */
        item flux_u : UFaceVolumeRate;
        item flux_v : VFaceVolumeRate;
        item conductance_u : UFaceVolumeRate;
        item conductance_v : VFaceVolumeRate;
        item sink : CellVolumeRate;
        assert constraint conductanceNonNegative {
            doc /* A conductance is non-negative, and zero on a face nothing diffuses across. */
        }
        assert constraint sinkNonNegative {
            doc /* The sink is non-negative. */
        }
    }

    /* --- The run file's transport datasets --- */

    item def StepIndex :> FieldArray {
        doc /* The step numbers of a series, one per row: int64, increasing. */
        attribute rows : Natural;
        attribute :>> dims = rows;
        attribute :>> dtype = DType::int64;
        attribute :>> unit : DimensionOneUnit = one;
    }

    item def TimeAxis :> FieldArray {
        doc /* The simulated times of a series, one per row, in seconds. */
        attribute rows : Natural;
        attribute :>> dims = rows;
        attribute :>> dtype = DType::float64;
        attribute :>> unit : DurationUnit = s;
    }

    item def FrameStack :> FieldArray {
        doc /* One class's stored fields, a frame per row: [frames, ny, nx], dataset C_k. */
        attribute frames : Natural;
        attribute :>> dims = (frames, grid.ny, grid.nx);
        attribute :>> dtype = DType::float64;
        attribute :>> unit : ParticleConcentrationUnit = m^-3;
    }

    item def BudgetRows :> FieldArray {
        doc /*
         * The budgets stored with the frames: [frames, classes, terms], the
         * terms named by the dataset's attribute in the order initial, inflow,
         * outflow, source, deposited_floor, deposited_ceiling, deposited_wall,
         * deposited_obstacle, current, leftover. An unknown term is stored as
         * NaN.
         */
        attribute frames : Natural;
        attribute classes : Natural;
        attribute terms : Natural = 10;
        attribute :>> dims = (frames, classes, terms);
        attribute :>> dtype = DType::float64;
        attribute :>> unit = m^-1;
    }

    item def SensorSeries :> FieldArray {
        doc /* A reading per step, per class or channel, per sensor: [steps, series, sensors]. */
        attribute steps : Natural;
        attribute series : Natural;
        attribute sensors : Natural;
        attribute :>> dims = (steps, series, sensors);
        attribute :>> dtype = DType::float64;
        attribute :>> unit : ParticleConcentrationUnit = m^-3;
    }

    item def SweepSeries :> FieldArray {
        doc /* Each class's Jacobi sweeps in its implicit solve, per step: [steps, classes], int32. */
        attribute steps : Natural;
        attribute classes : Natural;
        attribute :>> dims = (steps, classes);
        attribute :>> dtype = DType::int32;
        attribute :>> unit : DimensionOneUnit = one;
    }

    item def CappedSeries :> FieldArray {
        doc /* Whether each class's implicit solve stopped at its sweep cap, per step: [steps, classes]. */
        attribute steps : Natural;
        attribute classes : Natural;
        attribute :>> dims = (steps, classes);
        attribute :>> dtype = DType::bool8;
        attribute :>> unit : DimensionOneUnit = one;
    }

    item def ArrivalMaps :> FieldArray {
        doc /*
         * Per contaminating event, counter channel and cell, the first step
         * time at or after the event's onset at which the cell's channel was at
         * or above its threshold: [events, channels, ny, nx], seconds.
         */
        attribute events : Natural;
        attribute channels : Natural;
        attribute :>> dims = (events, channels, grid.ny, grid.nx);
        attribute :>> dtype = DType::float64;
        attribute :>> unit : DurationUnit = s;
    }

    item def TransportFrames {
        doc /*
         * The run file's /transport/ group (ADR-014 D): the frames of every
         * class with their steps and times, and the budgets beside them. It
         * grows by appending and keeps the keys of the animation's history
         * (steps, times, C_k).
         */
        item steps : StepIndex;
        item times : TimeAxis;
        item fields : FrameStack[1..*];
        item budgets : BudgetRows;
        assert constraint frameCadence {
            doc /*
             * A frame is stored at step 0, every solver.output_interval steps
             * and at the last step.
             */
        }
        assert constraint readBackBitwise {
            doc /*
             * Arrays are stored as little-endian float64 and read back bit for
             * bit, so a run file written before a change still restarts after
             * it.
             */
        }
    }

    item def SensorReadings {
        doc /*
         * The run file's /transport/sensors/ group: every sensor's reading at
         * every step from step 0, each class's own concentration and beside it
         * each counter channel's cumulative sum, with the sensor names.
         */
        item steps : StepIndex;
        item times : TimeAxis;
        item readings : SensorSeries;
        item channels : SensorSeries[0..1];
        assert constraint everyStep {
            doc /*
             * No step is missing: the readings are appended at each frame and
             * before each checkpoint, so a restart leaves no gap.
             */
        }
    }

    item def SweepCounts {
        doc /*
         * The run file's /transport/sweeps/ group (ADR-018 I): each class's
         * sweep count and cap flag at every step from step 1. A file written
         * before the group reads as counts unknown.
         */
        item steps : StepIndex;
        item sweeps : SweepSeries;
        item capped : CappedSeries;
    }

    item def AlertTable {
        doc /*
         * The run file's /transport/alerts/ group (ADR-015 C): one row per
         * alert, the sensor names and the counting as attributes, replaced
         * whole at each write. Its columns and the rule that opens and closes
         * an alert are the alert monitor's slice.
         */
        attribute alerts : Natural;
    }

    item def MarchCheckpoint {
        doc /*
         * The checkpoint file's /checkpoint/ group: the march's step and time,
         * the class fields and budgets, the fingerprint of the flow state it
         * was marching on, the start of the plan it stepped, and the named
         * arrays the march carries besides (the alert monitor's, the arrival
         * maps' and a clean-out's recovery tracker's).
         */
        attribute step : Natural;
        attribute time : DurationValue;
        item fields : ClassField[1..*];
        item budgets : MassBudget[1..*];
        assert constraint restartsBitwise {
            doc /*
             * A march continued from it is the uninterrupted march bit for
             * bit: the fields, the budgets and every later frame.
             */
        }
        assert constraint replacedWhole {
            doc /*
             * The checkpoint file is built whole under a temporary name and
             * moved over the old one, never written in place, so a kill at any
             * point leaves the previous checkpoint readable.
             */
        }
    }

    item def ArrivalRecord {
        doc /*
         * The run file's /arrival/ group (ADR-015 D): the class thresholds,
         * the events' names and onsets, and the arrival maps, with how they
         * were counted. Infinite where a cell that is not SOLID was not
         * reached; NaN in a SOLID cell.
         */
        item first_above : ArrivalMaps;
    }

    item def Configuration {
        doc /*
         * The validated, read-only parameter set of a run (src/config.py;
         * REQ-C01, REQ-C02, REQ-C03): every parameter a part reads comes from
         * it, in SI units. Its attributes are grouped by the function that
         * reads them; each group names its keys' meaning, and what the keys are
         * called is the code's.
         */
        attribute room : RoomSettings;
        attribute fluidAndParticles : FluidAndParticleSettings;
        attribute flowSolve : FlowSolveSettings;
        attribute transport : TransportSettings[0..1];
        attribute turbulence : TurbulenceSettings[0..1];
        attribute scenario : ScenarioSettings[0..1];
        attribute monitoring : MonitoringSettings;
        attribute placement : PlacementSettings[0..1];
        attribute runControl : RunControlSettings;
        assert constraint everyParameterFromIt {
            doc /*
             * Every simulation parameter a part reads comes from the
             * configuration, and no part defines its own (REQ-C01). The names a
             * key may take and the bounds on its values are the configuration
             * module's constants, which the parts import.
             */
        }
        assert constraint validatedAtLoad {
            doc /*
             * Every key is validated when it is loaded, each refusal naming the
             * key (REQ-C02): a missing key, a wrong type, a bool or a value that
             * is not finite where a number is expected, a value out of range, and
             * a key that its section or entry does not take: an unknown section
             * of the file, and an unknown key of the domain, fluid, particle,
             * HEPA reference, solver, transport, turbulence, transient and
             * placement blocks, of a segment, an obstacle, a sensor or a mesh
             * axis, and of the scenario and its events (every fixed-form
             * section since prompt 117). The thresholds by size are keyed by
             * diameter text, and a key that is no diameter is kept and passed
             * over where the limits are read.
             */
        }
        assert constraint scenarioIsItsBaseWithItsChanges {
            doc /*
             * A scenario's values are its base's with its own changes: its own
             * sections merged over the base's, mappings merging and lists
             * replacing whole, and each interval's configuration the merged base
             * with the boundary changes of the events active in it (REQ-C03).
             */
        }
        assert constraint siUnits {
            doc /* Every value is in SI units: metres, seconds, kilograms, pascals, kelvin. */
        }
        assert constraint recordsWhatItLoaded {
            doc /*
             * The configuration keeps the mapping it loaded, the file as read
             * or a scenario's merged base followed by its scenario section, and
             * a copy of it is what a run records and a restart is checked
             * against.
             */
        }
    }

    attribute def RoomSettings {
        doc /*
         * Read by defining the room and by representing it on a grid: the
         * room's width and height in metres and its cell counts along x and y;
         * the stretching of each axis (a geometric ratio of at least 1, or the
         * wall-adjacent width, or breakpoints, each a position with the width
         * wanted there); the named boundary segments, each with its type
         * (wall, velocity inlet, pressure outlet, fixed-flow outlet), its edge
         * or, for a vent, its obstacle and face, its extent, its prescribed
         * velocity, and the keys the concentration and the turbulence read on
         * it; and the obstacles, each a named box in metres.
         */
    }

    attribute def FluidAndParticleSettings {
        doc /*
         * Read by carrying the particles: the air's density (kg/m^3), its
         * dynamic viscosity (Pa s), its temperature (K) and its mean free path
         * (m); the particle sizes (m) and density (kg/m^3); the boundary layer
         * thickness of the deposition model (m); and the HEPA reference, the
         * single-pass efficiency at each of a set of diameters.
         */
    }

    attribute def FlowSolveSettings {
        doc /*
         * Read by solving the airflow: the outer iteration's tolerance and cap,
         * the velocity and pressure under-relaxation, the pressure
         * correction's relative residual and cap and its preconditioner, the
         * momentum sweeps per outer iteration, the stopping rule with its
         * iteration-error and mass-imbalance tolerances, the backend that runs
         * the solve, and, for a transient run, its time scheme, its per-step
         * tolerance and cap and the obstacle whose forces it reads.
         */
    }

    attribute def TransportSettings {
        doc /*
         * Read by carrying the particles: the Courant number the explicit
         * advection runs at, the advection scheme, the implicit diffusion
         * solve's cap and tolerance, REQ-T05's conservation limit and the
         * share of it the implicit solve's leftover is given, and the turbulent
         * Schmidt number. Absent in the velocity-only validation cases.
         */
    }

    attribute def TurbulenceSettings {
        doc /*
         * Read by solving the airflow: the turbulence model, its variant and
         * wall treatment, the pseudo-time Courant number and the advection
         * scheme of k and epsilon, the eddy viscosity's under-relaxation, and
         * the implicit solves' cap and tolerance. Present means the model is
         * on; absent, off.
         */
    }

    attribute def ScenarioSettings {
        doc /*
         * Read by running a scenario: the base configuration the scenario
         * extends, its events (each a name, a start and a duration and one
         * change: a segment replaced or its keys set, a particle source over a
         * box, or the initial concentration), its end time, and the hold time
         * after which a clean-out stops.
         */
    }

    attribute def MonitoringSettings {
        doc /*
         * Read by watching the sensors: the sensors, each a name and a point
         * in metres; the class limits, per particle size or from an ISO 14644-1
         * class number; and the counter channels, each class and every larger
         * one, summed in a fixed order.
         */
    }

    attribute def PlacementSettings {
        doc /*
         * Read by supporting decisions: the surfaces a sensor may be mounted
         * on, the standoff from them (m), the layout's sensor count, the rule
         * it is searched under, the coverage rule's time (s), the heights a
         * stand's inlet may stand at (m) and how many sensors take the
         * all-clear role.
         */
    }

    attribute def RunControlSettings {
        doc /*
         * Read by running a scenario and by recording it: the time step and
         * the end time (s), the output interval in steps, and the checkpoint
         * interval, in outer iterations of a steady solve and in steps of a
         * march.
         */
    }

    item def PhysicalConstants {
        doc /*
         * Gravity and the Boltzmann constant, each named with its SI unit and
         * defined once, in src/constants.py (REQ-C04). The reference air
         * properties are not held here: the air's density, viscosity,
         * temperature and mean free path at the reference conditions are
         * configuration, the fluid group (FluidAndParticleSettings), which is
         * the one place REQ-C04 asks them defined.
         */
        attribute gravity : AccelerationValue {
            doc /* Standard gravity, m/s^2, acting in -y. */
        }
        attribute boltzmannConstant : HeatCapacityValue {
            doc /* The Boltzmann constant, J/K, exact by the 2019 SI definition. */
        }
        assert constraint definedOnce {
            doc /*
             * Each constant is defined in one place, with its unit, and no part
             * defines its own copy; a constant's name and value do not change.
             */
        }
    }

    item def IntervalPlan {
        doc /*
         * What the scenario manager gives the march for one interval between
         * event boundaries (src/scenarios.py, ADR-014 A): the interval's start
         * and end, the fingerprint of its flow state, each class's source rate
         * at its start, and the initial fields of a run that has them.
         */
        item sources : SourceRate[0..*];
        item initial : ClassField[0..*];
        assert constraint constantOverTheInterval {
            doc /*
             * Every event starts and ends on an interval boundary, so the
             * sources and the boundary conditions are constant over an
             * interval.
             */
        }
    }

    /* --- The flow solve (migration slice 2, prompt 117) --- */

    item def CellPressure :> CellField {
        doc /* The pressure at the cell centres, pascals, a gauge relative to the solve's datum. */
        attribute :>> unit = Pa;
    }

    item def TurbulentKineticEnergy :> CellField {
        doc /* The turbulent kinetic energy k per unit mass at the cell centres, m^2/s^2. */
        attribute :>> unit = m^2/s^2;
    }

    item def DissipationRate :> CellField {
        doc /* Its dissipation rate eps per unit mass at the cell centres, m^2/s^3. */
        attribute :>> unit = m^2/s^3;
    }

    item def TurbulenceState {
        doc /*
         * k, eps and the kinematic eddy viscosity of a solve at the cell
         * centres (src/turbulence.py, ADR-012 A and C): float64 [ny, nx],
         * read-only, zero in SOLID cells. The model builds the eddy viscosity
         * as C_mu k^2 / eps; the coupled solve hands on its under-relaxed one.
         */
        item k : TurbulentKineticEnergy;
        item eps : DissipationRate;
        item nuT : EddyViscosity;
        assert constraint positiveInAir {
            doc /*
             * k and eps are positive and finite at every non-SOLID cell after
             * every outer iteration, and the eddy viscosity non-negative and
             * finite there (REQ-S15). Nothing is clipped: a step that would
             * leave a value at or below zero raises, naming the outer
             * iteration and the least value.
             */
        }
        assert constraint wallFloor {
            doc /*
             * At a wall cell eps is held at C_mu^(3/4) k^(3/2) / (kappa y_P) and
             * the production given, the law of the wall evaluated no closer than
             * the floor y*_0 (Y_STAR_FLOOR, the root of kappa y = ln(E y) above
             * 1 / kappa, 11.528 with kappa 0.41 and E 9.793), where it meets the
             * linear sublayer (REQ-S17, ADR-012 B).
             */
        }
    }

    item def FlowState {
        doc /*
         * A solved flow state (src/solver_staggered.py, FlowState): its faces,
         * the cell-centred pressure and, with the turbulence model, k, eps and
         * the eddy viscosity; the regime solved; the stop reason; the outer
         * iteration count. Frozen: read-only C-contiguous float64 copies,
         * finite. FlowStatePort carries it in place of the faces and the eddy
         * viscosity it carried before (prompt 117).
         */
        item faces : FaceVelocities;
        item p : CellPressure;
        item turbulence : TurbulenceState[0..1] {
            doc /* k, eps and the eddy viscosity all or none: present exactly when the turbulence model is on. */
        }
        attribute regime : String {
            doc /*
             * steady mean (solve_steady, a converged steady state) or
             * time-accurate (solve_transient, tier 2, the state at t_end).
             */
        }
        attribute stopReason : String[0..1] {
            doc /*
             * velocity_step_below_tol, error_estimate_and_continuity,
             * max_simple_iter or transient_t_end; none for a state handed on
             * mid-solve (a checkpoint's).
             */
        }
        attribute outer : Natural {
            doc /* The outer iterations the solve took, a resumed solve's from its start. */
        }
        assert constraint stoppedByItsRule {
            doc /*
             * A state whose stop reason is not its stopping rule's is never
             * handed to a consumer: a solve that reached max_simple_iter
             * leaves its steady checkpoint and is refused, naming the state,
             * the stop reason and the outer count, and a solve whose fields
             * went non-finite leaves no state at all.
             */
        }
        assert constraint finiteCopies {
            doc /*
             * Every array is a read-only, C-contiguous float64 copy of the
             * grid's shape, finite; k, eps and the eddy viscosity all or none.
             */
        }
    }

    item def ResidualSeries :> FieldArray {
        doc /* A scaled residual per outer iteration, dimensionless: [outer], float64. */
        attribute outer : Natural;
        attribute :>> dims = outer;
        attribute :>> dtype = DType::float64;
        attribute :>> unit : DimensionOneUnit = one;
    }

    item def VelocityStepSeries :> FieldArray {
        doc /* The largest velocity change of each outer iteration in the rule's window, m/s. */
        attribute steps : Natural;
        attribute :>> dims = steps;
        attribute :>> dtype = DType::float64;
        attribute :>> unit : SpeedUnit = SI::'m/s';
    }

    item def ViscosityStepSeries :> FieldArray {
        doc /* The largest eddy viscosity change of each outer iteration in the rule's window, m^2/s. */
        attribute steps : Natural;
        attribute :>> dims = steps;
        attribute :>> dtype = DType::float64;
        attribute :>> unit = m^2/s;
    }

    item def ConvergenceRecord {
        doc /*
         * How a solve converged (REQ-V04): the residual at every outer
         * iteration, the velocity steps and, with the turbulence model, the
         * eddy-viscosity steps, the stopping rule's name, version and the
         * values it read at the stop. Kept with the state it belongs to: the
         * run file writes it beside every flow state it stores, on every
         * backend, and reads it back with the state (src/solver_staggered.py,
         * ConvergenceRecord; src/io_manager.py, the flow state's convergence
         * group).
         */
        item residuals : ResidualSeries;
        item velocitySteps : VelocityStepSeries {
            doc /* The error_estimate rule's window at the stop, its last RATE_WINDOW steps, oldest first; empty under velocity_step. */
        }
        item viscositySteps : ViscosityStepSeries {
            doc /* The same for the eddy viscosity, with condition (e); empty without it. */
        }
        attribute stoppingRule : String {
            doc /* velocity_step or error_estimate. */
        }
        attribute ruleVersion : Natural[0..1] {
            doc /* The rule's version, 3, or 5 with condition (e); none under velocity_step. */
        }
        attribute readings : Real[0..*] {
            doc /*
             * By name, what the rule read at the outer iteration that ended the
             * solve: the residual under velocity_step; under error_estimate the
             * estimate of condition (a), the worst, absolute-summed and signed
             * cell imbalance, and with (e) the viscosity estimate.
             */
        }
        assert constraint oneResidualPerOuterIteration {
            doc /* The residual series holds exactly the state's outer count of entries. */
        }
        assert constraint readBackBitwise {
            doc /* Every series is stored as little-endian float64 and read back bit for bit. */
        }
        assert constraint notRecordedIsNotEmpty {
            doc /*
             * A state written before the record existed reads as convergence
             * not recorded, never as an empty series.
             */
        }
    }

    item def VelocityConditions {
        doc /*
         * Per face of the staggered layout, the prescribed velocity the
         * velocity boundary layer and the vents impose (src/boundary_staggered.py,
         * src/boundary_vents.py), from EdgeCoverage, walls at zero: the
         * normal components on the domain-edge faces and the vents' faces,
         * which are storage locations, and the tangential and pressure-outlet
         * data, which have none on the wall (REQ-S12). Read-only.
         */
        item u : UFaceSpeed {
            doc /* The prescribed normal velocity on each vertical domain-edge or vent face; not read elsewhere. */
        }
        item v : VFaceSpeed {
            doc /* The same on each horizontal domain-edge or vent face. */
        }
        item prescribedU : UFaceMask {
            doc /* The vertical faces whose normal velocity is prescribed: walls, inlets, fixed-flow outlets and vents. */
        }
        item prescribedV : VFaceMask {
            doc /* The same for the horizontal faces. */
        }
        assert constraint directOnTheFaces {
            doc /*
             * Dirichlet values are written on the staggered components at the
             * wall's own location, with no ghost cell; nothing is written
             * outside the domain and nothing to the pressure (REQ-S12).
             */
        }
        assert constraint wallsAtZero {
            doc /*
             * A wall, a SOLID cell behind an edge face included, prescribes
             * zero normal velocity; a moving wall its tangential speed.
             */
        }
        assert constraint fixedFlowResolved {
            doc /*
             * A fixed-flow outlet is Dirichlet in both components: its stated
             * outward velocity, or the equal share of the discrete inflow less
             * the stated outflow over the faces of the segments that state
             * none, and zero tangentially. It is neither a pressure outlet nor
             * inflow (REQ-S18).
             */
        }
        assert constraint balancedOnTheFaces {
            doc /*
             * With every outlet stating its velocity and no pressure outlet, the
             * stated outflow equals the inflow on the mesh's faces to
             * MESH_BALANCE_TOLERANCE (1e-12) relative, and a recirculating
             * vent's flow its intake's.
             */
        }
    }

    item def ForceSeries :> FieldArray {
        doc /* A force per metre of depth at each time step, N/m: [steps], float64. */
        attribute steps : Natural;
        attribute :>> dims = steps;
        attribute :>> dtype = DType::float64;
        attribute :>> unit = N/m;
    }

    item def ObstacleForceSeries {
        doc /*
         * The drag and the lift on one named obstacle at every step of a
         * time-accurate solve (src/forces.py, ADR-014 F), and the Strouhal
         * reading derived from the lift.
         */
        item drag : ForceSeries {
            doc /* The x-force, positive downstream: the pressure of the live cell beside each face and the shear by the momentum predictor's obstacle wall stencil. */
        }
        item lift : ForceSeries {
            doc /* The y-force, positive up. */
        }
        attribute strouhal : Real[0..1] {
            doc /*
             * f D / U from the mean spacing of the lift's last eleven upward
             * zero crossings, D the obstacle's height and U the reference
             * velocity; none for fewer than ten periods.
             */
        }
        assert constraint coefficientsOverTheDynamicHead {
            doc /* The coefficients are the forces over 0.5 rho U^2 D. */
        }
        assert constraint spectralCheck {
            doc /*
             * The reading carries the spectrum's peak over the same window and
             * whether the two agree within one resolution D / (U T).
             */
        }
    }

    /* --- Operating the room (migration slice 3, prompt 118) --- */

    item def TimelineEvent {
        doc /*
         * One event of a scenario's timeline (src/config.py, EventSpec): its
         * name, its start, its duration or none for an initial state, and the
         * change it makes.
         */
        attribute name : String;
        attribute startsAt : DurationValue {
            doc /* Seconds from the run's start; 0 for an initial state. */
        }
        attribute duration : DurationValue[0..1] {
            doc /* Seconds; none for an initial state, which holds from the start. */
        }
        attribute change : String {
            doc /*
             * A boundary state (a segment replaced, or a segment's keys set) or
             * a source (a particle source over a box, or the initial
             * concentration).
             */
        }
    }

    item def ScenarioTimeline {
        doc /*
         * The events of a scenario in time order, each with its start, its
         * duration or none for an initial state, and the change it makes (a
         * boundary state or a source); the run's end. IntervalPlan is derived
         * from it (src/scenarios.py, ScenarioManager; ADR-014 A and B).
         */
        item events : TimelineEvent[0..*];
        attribute runEnd : DurationValue {
            doc /* The run's end, t_end, seconds. */
        }
        assert constraint inTimeOrder {
            doc /* The events are in the order of their starts, and each ends at or before the run's end. */
        }
        assert constraint intervalsAtEventBoundaries {
            doc /*
             * The intervals derived from it cover the run from 0 to its end
             * without gaps, and their boundaries are every event's start and
             * end: an event is active from its start and has expired at its
             * end, and none starts or ends inside an interval.
             */
        }
        assert constraint flowStatesByTheVelocityKeys {
            doc /*
             * An interval's flow state is keyed by a fingerprint of the segment
             * keys the velocity layer reads, over the segments in configuration
             * order with contiguous pieces of one segment joined, so an event
             * that changes only what the transport reads adds no flow state.
             */
        }
    }

    item def SensorLayout {
        doc /*
         * A set of sensor positions on the candidate set the configuration
         * allows (the mountable surfaces, stands from the configured lower
         * bound), each with its cell (src/placement.py, candidates and Layout).
         */
        attribute cells : Natural[0..*] {
            doc /* Each sensor's cell as (j, i), a searched layout's sorted by (j, i). */
        }
        attribute surfaces : String[1..*] {
            doc /*
             * The mountable surfaces of the candidate set: walls, ceiling,
             * obstacle tops, obstacle sides, a floor stand or free air.
             */
        }
        assert constraint onTheCandidates {
            doc /*
             * Every position is a candidate: a cell that is not SOLID, within
             * the standoff of a named surface's faces to the room, or a stand
             * cell whose centre's height above the floor lies in the
             * configured band with no SOLID cell below it; never a cell with a
             * face on an opening or within the standoff of one, or inside or
             * within the standoff of a source box, under any scored scenario.
             */
        }
        assert constraint distinctCells {
            doc /* No cell twice, none SOLID and none off the grid. */
        }
    }

    item def LayoutScore {
        doc /*
         * For a layout over a set of runs: each sensor's detection latency per
         * run, the rule it was ranked by (worst case, mean, coverage within a
         * stated time) and its rank (REQ-A05; src/placement.py, Units, Score,
         * Layout and rank).
         */
        attribute latencies : DurationValue[0..*] {
            doc /*
             * Per unit (scenario, contaminating event, counter channel), the
             * least latency over the layout's cells, seconds after the event's
             * onset; infinite where no cell detects it.
             */
        }
        attribute rule : String {
            doc /* worst_case or mean; coverage is read beside them at a stated time. */
        }
        attribute worst : DurationValue {
            doc /* The largest latency over the units; infinite when a unit is undetected. */
        }
        attribute mean : DurationValue {
            doc /* The mean over the units of the latency capped at the unit's run's remaining time. */
        }
        attribute coverage : Real[0..1] {
            doc /* The fraction of the units detected at or within the stated time; none without one. */
        }
        attribute rank : Natural {
            doc /* Its place among the layouts ranked with it: by the worst case, then the mean. */
        }
        assert constraint oneUnitSetOneCounting {
            doc /*
             * Layouts are ranked over one set of units and one counting; two
             * unit sets or two countings are refused, never compared.
             */
        }
        assert constraint frameResolvedFlagged {
            doc /*
             * A score over maps rebuilt from stored frames says so: its
             * latencies are upper bounds on the step's.
             */
        }
    }

    item def ClearScore {
        doc /*
         * For a layout: each all-clear unit's clear time, the room's clear time
         * with the cell that sets it, and the premature interval between them,
         * frame-resolved with the frame spacing stated (REQ-A07;
         * src/placement.py, ClearUnits and ClearScore).
         */
        attribute layoutClear : DurationValue[0..*] {
            doc /* Per unit, the layout's clear time, the latest of its cells'; infinite when one is not clear. */
        }
        attribute roomClear : DurationValue[0..*] {
            doc /* Per unit, the room's clear time, the latest over the live cells. */
        }
        attribute roomCells : Natural[0..*] {
            doc /* Per unit, (j, i) of the live cell that sets the room's clear time. */
        }
        attribute premature : DurationValue[0..*] {
            doc /* Per unit, the room's clear time less the layout's; not a number where either is not clear. */
        }
        attribute spacing : DurationValue[0..*] {
            doc /* Per unit, the largest spacing of the stored frames after the scenario's last event: the clear times' resolution. */
        }
        assert constraint frameResolved {
            doc /*
             * Every clear time is read from the stored frames at or after the
             * end of the scenario's last event, and is late by up to the frame
             * spacing.
             */
        }
    }

    item def DeviceClaim {
        doc /*
         * Which run holds the device, from when; held by one run at a time;
         * released when the run ends or its process dies (src/device_lock.py,
         * DeviceLock, hold_for_device and inherited_fd; prompt 107).
         */
        attribute holder : String {
            doc /* The process that holds it, by its id, as the lock's file names it. */
        }
        attribute since : String {
            doc /* When it was taken, as the lock's file states it. */
        }
        attribute waited : DurationValue {
            doc /* The seconds the run waited for it. */
        }
        assert constraint oneRunAtATime {
            doc /*
             * The claim is the operating system's exclusive lock on one file
             * under the user's home, or the file a variable names for a test;
             * a second run waits for it and says so.
             */
        }
        assert constraint releasedWithItsProcess {
            doc /*
             * It ends with the last process holding the file open, however
             * that process ends; nothing serves it and nothing listens.
             */
        }
        assert constraint handedToTheChild {
            doc /*
             * A child the holder starts holds it through the inherited open
             * file and takes no other; a handed descriptor that is not the
             * lock's file, or is that file where another process holds the
             * lock, is refused.
             */
        }
    }

    /* --- The decision tools' release record (prompt 112; REQ-D01) --- */

    abstract item def RecordArray :> FieldArray {
        doc /*
         * A dataset of the release record: shaped on its release spots, its
         * points and its levels, not on the grid. The record is one HDF5 file;
         * each dataset sits at the file's root under its member's name in
         * ReleaseRecord, and carries its unit as the attribute "unit".
         */
        attribute spots : Natural;
        attribute points : Natural;
        attribute levels : Natural;
    }

    item def LadderLevels :> RecordArray {
        doc /* The ladder's levels, ascending: particles per cubic metre per unit release. */
        attribute :>> dims = levels;
        attribute :>> dtype = DType::float64;
        attribute :>> unit : ParticleConcentrationUnit = m^-3;
    }

    item def SpotBoxes :> RecordArray {
        doc /* Each spot's release box: x_start, x_end, y_start, y_end, metres. */
        attribute :>> dims = (spots, 4);
        attribute :>> dtype = DType::float64;
        attribute :>> unit : LengthUnit = m;
    }

    item def SpotPositions :> RecordArray {
        doc /* Each spot's box centre, x and y, metres. */
        attribute :>> dims = (spots, 2);
        attribute :>> dtype = DType::float64;
        attribute :>> unit : LengthUnit = m;
    }

    item def SpotNames :> RecordArray {
        doc /* Each spot's name, dust_x<cm>_y<cm> from its box's lower-left corner, UTF-8. */
        attribute :>> dims = spots;
        attribute :>> dtype = DType::utf8;
        attribute :>> unit : DimensionOneUnit = one;
    }

    item def SpotFlags :> RecordArray {
        doc /* A true or false mark per spot. */
        attribute :>> dims = spots;
        attribute :>> dtype = DType::bool8;
        attribute :>> unit : DimensionOneUnit = one;
    }

    item def SpotTimes :> RecordArray {
        doc /* A time per spot, seconds from the release's start. */
        attribute :>> dims = spots;
        attribute :>> dtype = DType::float64;
        attribute :>> unit : DurationUnit = s;
    }

    item def SpotLevels :> RecordArray {
        doc /* A reading per spot, particles per cubic metre per unit release. */
        attribute :>> dims = spots;
        attribute :>> dtype = DType::float64;
        attribute :>> unit : ParticleConcentrationUnit = m^-3;
    }

    item def PointCells :> RecordArray {
        doc /* Each point's cell, (j, i): its row and its column on the grid. */
        attribute :>> dims = (points, 2);
        attribute :>> dtype = DType::int64;
        attribute :>> unit : DimensionOneUnit = one;
    }

    item def PointPositions :> RecordArray {
        doc /* Each point's cell centre, x and y, metres. */
        attribute :>> dims = (points, 2);
        attribute :>> dtype = DType::float64;
        attribute :>> unit : LengthUnit = m;
    }

    item def PointNames :> RecordArray {
        doc /* A configured sensor's name, empty for a candidate, UTF-8. */
        attribute :>> dims = points;
        attribute :>> dtype = DType::utf8;
        attribute :>> unit : DimensionOneUnit = one;
    }

    item def PointFlags :> RecordArray {
        doc /* A true or false mark per point. */
        attribute :>> dims = points;
        attribute :>> dtype = DType::bool8;
        attribute :>> unit : DimensionOneUnit = one;
    }

    item def ReachTimes :> RecordArray {
        doc /*
         * The first time each point's reading per unit release reaches each
         * level, seconds from the release's start; float32, to keep the
         * record small (its resolution is the frame spacing).
         */
        attribute :>> dims = (spots, points, levels);
        attribute :>> dtype = DType::float32;
        attribute :>> unit : DurationUnit = s;
    }

    item def PointPeaks :> RecordArray {
        doc /* Each point's highest reading per unit release, particles per cubic metre. */
        attribute :>> dims = (spots, points);
        attribute :>> dtype = DType::float64;
        attribute :>> unit : ParticleConcentrationUnit = m^-3;
    }

    item def PeakTimes :> RecordArray {
        doc /* The first time each point's peak was read, seconds; float32 as ReachTimes. */
        attribute :>> dims = (spots, points);
        attribute :>> dtype = DType::float32;
        attribute :>> unit : DurationUnit = s;
    }

    item def RoomTimes :> RecordArray {
        doc /* At each level, the last time any air cell was at or above it, seconds. */
        attribute :>> dims = (spots, levels);
        attribute :>> dtype = DType::float64;
        attribute :>> unit : DurationUnit = s;
    }

    item def ReleaseRecord {
        doc /*
         * The release batch's file (REQ-D01; src/release_batch.py): for the
         * normal operation flow state, a release of one unit (the equipment
         * dust scenario's own: its emission per class for its duration) at
         * each release spot, read at every point of the candidate set and at
         * the configured sensors, on the cumulative channel the attribute
         * channel names. Every reading is per unit release: a release of
         * size s reads s times it, since transport is linear and the room's
         * background is zero. Every time is in seconds from the release's
         * start, read from the run's stored frames. Never reached is +inf
         * for a point's time, and no air cell ever at or above is -inf for
         * the room's. The page of prompt 113 reads this item and nothing
         * else of the batch. The flow state the runs read is named by its
         * stop, outer count, rule version (0 for a rule without versions)
         * and its file's SHA-256 (prompt 120, AUD-14): the page's data is
         * made only from records whose flow stopped by the room's rule.
         */
        attribute format : String;
        attribute channel : Natural;
        attribute channel_diameter : Real;
        attribute channel_classes : Natural[1..*];
        attribute counting : String;
        attribute class_limit : Real;
        attribute release_onset : Real;
        attribute release_duration : Real;
        attribute release_emission : Real[1..*];
        attribute lowest_floor : Real;
        attribute size_range : Real[2];
        attribute levels_per_decade : Natural;
        attribute default_floor : Real;
        attribute counter_flow_rate : Real;
        attribute counter_sample_time : Real;
        attribute counter_count : Real;
        attribute tolerance : Real;
        attribute hold : Real;
        attribute cap : Real;
        attribute spacing : Real;
        attribute output_interval : Natural;
        attribute grid : Natural[2];
        attribute batch_sha256 : String;
        attribute base_sha256 : String;
        attribute scenario_sha256 : String;
        attribute flow_fingerprint : String;
        attribute flow_stop_reason : String;
        attribute flow_outer : Natural;
        attribute flow_rule_version : Natural;
        attribute flow_sha256 : String;
        attribute commit : String;

        item levels : LadderLevels;
        item spot_box : SpotBoxes;
        item spot_centre : SpotPositions;
        item spot_name : SpotNames;
        item spot_extra : SpotFlags;
        item spot_run_end : SpotTimes;
        item spot_capped : SpotFlags;
        item spot_frame_interval : SpotTimes;
        item point_cell : PointCells;
        item point_centre : PointPositions;
        item point_name : PointNames;
        item point_configured : PointFlags;
        item first_reach : ReachTimes;
        item peak : PointPeaks;
        item peak_time : PeakTimes;
        item room_last_above : RoomTimes;
        item room_peak : SpotLevels;
        item room_peak_time : SpotTimes;

        assert constraint levelsSpanTheLadder {
            doc /*
             * levels rise strictly, levels_per_decade to a decade, from
             * lowest_floor over the largest size to at least class_limit over
             * the smallest.
             */
        }
        assert constraint spotsAreInTheAir {
            doc /*
             * Every spot's box holds at least one cell centre, and none of
             * its cells is SOLID or within the standoff of an inlet or outlet
             * face; its centre is the box's.
             */
        }
        assert constraint pointsAreTheCandidatesThenTheSensors {
            doc /*
             * point_cell is placement.candidates over the placement section's
             * mountable set, in row-major order, then the configured sensors'
             * cells in the configuration's order; point_configured and
             * point_name mark the second part.
             */
        }
        assert constraint reachIsNeverOrWithinTheRun {
            doc /*
             * Each first_reach is +inf (never reached) or a time from 0 to
             * the spot's spot_run_end, and it does not fall as the level
             * rises.
             */
        }
        assert constraint reachedExactlyUpToThePeak {
            doc /*
             * A level is reached at a point exactly when it is at or below
             * the point's peak; peak_time is +inf where the peak is zero and
             * otherwise no earlier than the reach of any level at or below
             * the peak.
             */
        }
        assert constraint roomIsNeverOrWithinTheRun {
            doc /*
             * Each room_last_above is -inf (no air cell ever at or above) or
             * a time from 0 to spot_run_end; it does not rise as the level
             * rises, and it is finite exactly when the level is at or below
             * room_peak. room_peak_time is the last of the run's frames at
             * room_peak.
             */
        }
        assert constraint cappedRunsReachTheCap {
            doc /*
             * A spot flagged capped ran to the cap: its run ends within one
             * frame of the cap less the release's start. A spot not flagged
             * kept every air cell below class_limit over the largest size
             * for at least hold before its run's end.
             */
        }
    }

    /* --- Ports --- */

    port def ConfigurationPort {
        doc /* The configuration, to a part that reads its own keys of it. */
        out constant item config : Configuration;
    }

    port def GridPort {
        doc /* The mesh, to a part that shapes its arrays on it. */
        out constant item grid : Grid;
    }

    port def ConstantsPort {
        doc /* The physical constants, to a part that computes with them. */
        out constant item constants : PhysicalConstants;
    }

    port def LayoutPort {
        doc /*
         * The staggered layout, to a part that makes, passes or reads face and
         * centre arrays on it, with the edge-cell inputs of every domain edge
         * and obstacle face.
         */
        out constant item layout : StaggeredLayout;
        out constant item edgeCells : EdgeCellInputs[0..*];
    }

    port def CoveragePort {
        doc /* The coverage of every face of a domain edge or an obstacle face, to a boundary layer. */
        out constant item coverage : EdgeCoverage[0..*];
    }

    port def FlowStatePort {
        doc /*
         * A flow state its stopping rule stopped, with the convergence record
         * kept with it (prompt 117: FlowState in place of the faces and the
         * eddy viscosity it carried).
         */
        out constant item solved : FlowState;
        out constant item convergence : ConvergenceRecord[0..1];
        out constant item wallFriction : WallFriction;
    }

    port def VelocityConditionsPort {
        doc /* The velocity conditions on the staggered faces, to a part that imposes, reads or keeps them. */
        out constant item conditions : VelocityConditions;
    }

    port def TurbulenceStatePort {
        doc /* The turbulence model's k, eps and eddy viscosity, to the solve that couples them. */
        out constant item turbulence : TurbulenceState;
    }

    port def ObstacleForcePort {
        doc /* The forces on a named obstacle per step, and the Strouhal reading. */
        out item forces : ObstacleForceSeries;
    }

    port def IntervalPlanPort {
        doc /*
         * The intervals the march receives from the scenario manager, each
         * with its sources (src/scenarios.py, ScenarioManager.intervals and
         * sources_at). The timeline they are derived from is the manager's
         * own and does not cross to the march (prompt 119; it was carried
         * here beside the intervals by prompt 118).
         */
        out constant item plan : IntervalPlan[1..*];
    }

    port def SensorPlacementPort {
        doc /*
         * What placement gives a reader of the run files: a layout, its score
         * over the runs' units and its all-clear reading.
         */
        out item layout : SensorLayout[0..*];
        out item score : LayoutScore[0..*];
        out item clear : ClearScore[0..*];
    }

    port def DeviceClaimPort {
        doc /* The device's claim, taken by a run before it opens the device. */
        out item claim : DeviceClaim;
    }

    port def ParticlePropertiesPort {
        doc /* The per-class transport properties. */
        out constant item properties : ParticleProperties;
    }

    port def ConcentrationConditionsPort {
        doc /* The per-class face conditions. */
        out constant item faces : ConcentrationFaces[1..*];
    }

    port def ScalarSchemePort {
        doc /*
         * The shared scalar scheme as a service: the caller hands a field and
         * what it formed for the step, and receives the advective flux and the
         * implicit solve's result. Neither input is written.
         */
        in constant item field : ClassField;
        in constant item inputs : SchemeInputs;
        out item flux : AdvectiveFlux;
        out item result : ImplicitResult;
    }

    port def TransportStepPort {
        doc /*
         * One explicit step of one particle class, as a service: the march
         * hands the faces, the class's field and the step, with the sources,
         * the eddy viscosity and a drift where there are any, and receives the
         * new field, the class's budget and the stable step of the faces.
         */
        in constant item faces : FaceVelocities;
        in constant item field : ClassField;
        in item step : TimeStep;
        in constant item sources : SourceRate[0..1];
        in constant item eddyViscosity : EddyViscosity[0..1];
        in constant item drift : FaceDrift[0..1];
        out item advanced : ClassField;
        out item budget : MassBudget;
        out item stableStep : StableStep;
    }

    port def BudgetPort {
        doc /* A class's budget, whose terms a record stores by name. */
        out constant item budget : MassBudget;
    }

    port def ObservedFieldsPort {
        doc /* The class fields after a step, for an observer that reads them. */
        out constant item fields : ClassField[1..*];
    }

    port def SensorRecordPort {
        doc /* What the alert monitor returns to the march: the sensors' readings and the alert table. */
        out item readings : SensorReadings;
        out item alerts : AlertTable;
    }

    port def ArrivalRecordPort {
        doc /* The arrival maps of a run, as the record the run file stores. */
        out item arrival : ArrivalRecord;
    }

    port def TransportRecordsPort {
        doc /*
         * What the march writes to the run file and its checkpoint file, and
         * the checkpoint a restart reads back.
         */
        out item frames : TransportFrames;
        out item sensors : SensorReadings[0..1];
        out item sweeps : SweepCounts;
        out item alerts : AlertTable[0..1];
        out item checkpoint : MarchCheckpoint;
        in item restored : MarchCheckpoint[0..1];
    }

    port def ReleaseRecordPort {
        doc /* The release batch's file, to a part that reads it. */
        out constant item record : ReleaseRecord;
    }

    /* --- Interfaces --- */

    interface def ConfigurationContract {
        doc /* REQ-C01: a part takes its parameters from the configuration and defines none of its own. */
        end provider : ConfigurationPort;
        end consumer : ~ConfigurationPort;
    }

    interface def GridContract {
        doc /* Every array a part makes or receives is shaped on the one mesh of the run. */
        end provider : GridPort;
        end consumer : ~GridPort;
    }

    interface def ConstantsContract {
        doc /* REQ-C04: a part computes with the constants defined once and defines none of its own. */
        end provider : ConstantsPort;
        end consumer : ~ConstantsPort;
    }

    interface def LayoutContract {
        doc /*
         * REQ-S07: every face and centre array a part makes or receives is
         * arranged as the layout says, and every boundary layer reads an
         * edge's faces from the one derivation (REQ-S12.1).
         */
        end provider : LayoutPort;
        end consumer : ~LayoutPort;
    }

    interface def CoverageContract {
        doc /*
         * REQ-S12.1: the interpretation of the boundary segments is made once
         * and every boundary layer reads it.
         */
        end provider : CoveragePort;
        end consumer : ~CoveragePort;
    }

    interface def FlowStateContract {
        doc /*
         * REQ-S13: the transport is advected by the faces the flow solver
         * enforced continuity on; REQ-V04: a state is kept with its
         * convergence record.
         */
        end provider : FlowStatePort;
        end consumer : ~FlowStatePort;
    }

    interface def VelocityConditionsContract {
        doc /*
         * REQ-S12 and REQ-S12.1: every part of the flow solve reads the one
         * set of prescribed face velocities, derived once from the shared
         * coverage, and none writes it.
         */
        end provider : VelocityConditionsPort;
        end consumer : ~VelocityConditionsPort;
    }

    interface def TurbulenceStateContract {
        doc /* REQ-S14 and REQ-S15: the coupled solve reads k, eps and the eddy viscosity the model keeps positive. */
        end provider : TurbulenceStatePort;
        end consumer : ~TurbulenceStatePort;
    }

    interface def ObstacleForceContract {
        doc /* ADR-014 F: the forces a time-accurate run records per step are the gauge's, by the predictor's stencils. */
        end provider : ObstacleForcePort;
        end consumer : ~ObstacleForcePort;
    }

    interface def IntervalPlanContract {
        doc /* ADR-014 A: the event model is the scenario manager's; the march steps what it is given. */
        end provider : IntervalPlanPort;
        end consumer : ~IntervalPlanPort;
    }

    interface def ParticlePropertiesContract {
        doc /* REQ-T03, REQ-T04, REQ-T09, REQ-T10: one source of each class's properties. */
        end provider : ParticlePropertiesPort;
        end consumer : ~ParticlePropertiesPort;
    }

    interface def ConcentrationConditionsContract {
        doc /* ADR-011 E: the boundary layer hands data, and the transport solver forms the fluxes. */
        end provider : ConcentrationConditionsPort;
        end consumer : ~ConcentrationConditionsPort;
    }

    interface def ScalarSchemeContract {
        doc /* The face value, the advective flux and the implicit solve, shared with the turbulence model. */
        end scheme : ScalarSchemePort;
        end caller : ~ScalarSchemePort;
    }

    interface def TransportStepContract {
        doc /* ADR-011 C: one call advances one class one step; the march owns the loop. */
        end solver : TransportStepPort;
        end march : ~TransportStepPort;
    }

    interface def BudgetContract {
        doc /* ADR-011 F: the budget's terms and their order, which the run file stores by name. */
        end provider : BudgetPort;
        end consumer : ~BudgetPort;
    }

    interface def ObservedFieldsContract {
        doc /* REQ-A06: the monitor reads the fields the march hands it and never writes them. */
        end provider : ObservedFieldsPort;
        end observer : ~ObservedFieldsPort;
    }

    interface def SensorRecordContract {
        doc /* ADR-015 C: the readings the monitor took are the ones the run file stores. */
        end provider : SensorRecordPort;
        end consumer : ~SensorRecordPort;
    }

    interface def ArrivalRecordContract {
        doc /* ADR-015 D: the arrival maps are stored as the record the run file defines. */
        end provider : ArrivalRecordPort;
        end consumer : ~ArrivalRecordPort;
    }

    interface def TransportRecordsContract {
        doc /* ADR-014 D: the run file and its checkpoint, from which a killed run continues. */
        end writer : TransportRecordsPort;
        end store : ~TransportRecordsPort;
    }

    interface def ReleaseRecordContract {
        doc /*
         * REQ-D01 and REQ-D07: a reader of the release record reads what the
         * item states, per unit release, and writes nothing of it.
         */
        end provider : ReleaseRecordPort;
        end reader : ~ReleaseRecordPort;
    }
}
