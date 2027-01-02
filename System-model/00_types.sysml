package CFD_Types {
    doc /*
     * Enumerations and metadata definitions the rest of the system model uses
     * (ADR-019). The model is the authority for the system's structure, its
     * interfaces, its requirements and what verifies them; why a thing was
     * decided stays in the ADRs and ECRs, and how the code does its work stays
     * in the code.
     */

    private import ScalarValues::*;

    enum def DType {
        doc /* The NumPy element types the arrays that cross a boundary are stored in. */
        enum float64;
        enum float32;
        enum int32;
        enum int64;
        enum bool8;
        enum utf8;
    }

    enum def Layout {
        doc /* How an array's elements are laid out in memory. One value: SYSTEM.md 3.3 allows no other. */
        enum rowMajorContiguous;
    }

    enum def RequirementStatus {
        doc /*
         * Where a requirement stands. A requirement keeps the status it had in
         * docs/SYSTEM.md when it is carried into the model (ADR-019 H.3).
         * A deferred one is approved and waits for a later phase, which
         * ReqMeta's deferredTo names with the reason (Alex, 2027-01-01).
         */
        enum accepted;
        enum deferred;
        enum proposed;
        enum retired;
    }

    enum def VerificationMethod {
        doc /* How a verification case settles its requirement. */
        enum Test;
        enum Inspection;
        enum Analysis;
        enum Demonstration;
    }

    enum def RunsOn {
        doc /*
         * Where a case's tests run. A case that runs in CI is settled by the
         * test run's own JUnit XML. A case run on the machine of record names
         * the report that holds its result, and the check confirms only that
         * its tests exist and are collected (ADR-019 D.3). A case settled at
         * review is an inspection, and names the rule the reviewer applies.
         */
        enum ci;
        enum machineOfRecord;
        enum review;
    }

    enum def ModuleRole {
        doc /*
         * Whether a part is modelled in a slice that has landed, is named
         * only because a modelled part's items come from it or go to it, or
         * is planned: named before it is built, with no module yet and the
         * prompt that builds it said (prompt 112: the decision page).
         */
        enum modelled;
        enum external;
        enum planned;
    }

    metadata def ModuleAllocation {
        doc /*
         * Ties a part definition to the Python module that implements it. A
         * planned part has no module yet and names the prompt that builds it.
         */
        attribute module : String;
        attribute role : ModuleRole;
        attribute plannedIn : String[0..1];
    }

    metadata def PendingModules {
        doc /*
         * The modules under src/ that no part is allocated to yet, slice by
         * slice until the list is empty (ADR-019 G). A module that is neither
         * here nor allocated fails the structure check.
         */
        attribute modules : String[0..*];
    }

    enum def RequirementKind {
        doc /*
         * What a requirement constrains (two-layer model, Alex 2026-12-15).
         * A capability says what the system must achieve and is satisfied by
         * a logical function of CFD_Logical; it survives a change of the code
         * that implements it (2D to 3D). A design constraint says how this
         * implementation achieves it (a scheme, a grid arrangement, an
         * implementation language) and is satisfied by a physical part of
         * CFD_Architecture. Changing either is Alex's decision (charter
         * section 5).
         */
        enum capability;
        enum designConstraint;
    }

    metadata def ReqMeta {
        doc /*
         * The status of a requirement of the register, and its kind. The kind
         * is optional while the migration to the two-layer model is under way
         * (prompt 115); every requirement carries one when it ends.
         * deferredTo says, in words, the later phase a deferred requirement
         * waits for and why. It is filled if and only if the status is
         * deferred, and every case of a deferred requirement is pending.
         */
        attribute status : RequirementStatus;
        attribute kind : RequirementKind[0..1];
        attribute deferredTo : String[0..1];
    }

    metadata def ObligationMeta {
        doc /*
         * Where an obligation was stated in docs/SYSTEM.md, and what it comes
         * from when that is not a requirement the model holds. A parent the
         * model holds is linked by a derivation connection, not named here.
         * pendingParent named a requirement docs/SYSTEM.md's register held and
         * the model did not yet; since the last migration slice (prompt 119)
         * none is left, and the tool reads one as a finding. decision names the decision
         * record an obligation rests on when no requirement of the register
         * states it.
         */
        attribute source : String;
        attribute pendingParent : String[0..*];
        attribute decision : String[0..*];
    }

    metadata def VerifyMeta {
        doc /*
         * What a verification case names: its tests, as tests/file.py,
         * tests/file.py::Class or tests/file.py::Class::test, and for a case
         * not settled by a CI test the records that hold its result (a report
         * under docs/, or a harness row as benchmarks/results.jsonl#case).
         * Whether a test passed is never written here. A case whose tests are
         * built by a later prompt names that prompt as pendingOn and no test
         * yet; once its tests exist it names them and is no longer pending.
         */
        attribute method : VerificationMethod;
        attribute runsOn : RunsOn;
        attribute tests : String[0..*];
        attribute records : String[0..*];
        attribute pendingOn : String[0..1];
    }
}
