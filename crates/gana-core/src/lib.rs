//! Shared ownership of versioned payloads and checked, fixed selectors.
//!
//! No Python objects or callbacks live in the core. IDs are append-only
//! positions; references never point into a vector that can reallocate.

mod affine;
mod affine_storage;
pub mod axes;
mod certificate;
mod coordinates;
mod decision;
pub mod derived;
mod domain;
mod elimination;
mod evaluation;
mod exact_rows;
pub use evaluation::{
    collect_columns, combine_terms, evaluate, subtotals, EvaluationPlan, Operand, Scalar, Subtotal,
};
pub use exact_rows::ExactRows;
mod fixed;
pub use fixed::FixedAxes;
mod formulation;
mod membership;
mod model;
mod parameter;
pub use parameter::{partial_values, ParameterPlan};
mod parametric;
mod policy;
mod precision;
pub use policy::{AffineMap, Policy, PolicyError, PolicyPoint};
mod recovery;
mod reduction;
mod registration;
mod registry;
mod relation;
mod selector;
mod session;
pub mod solution;
mod solver;
mod sparse;
mod sparse_plan;
mod sparse_storage;
mod storage;
mod symbolic;

pub use affine::{Affine, AlgebraError, Number, Row, Term};
pub use affine_storage::{Costs, NumberBuffer};
pub use certificate::{verify_certificate, Inequality, Ratio};
pub use coordinates::{
    Additions, Coordinates, Dictionary, Groups, MergePositions, SelectionWindow, WindowSlot,
};
pub use decision::{DecisionDomain, Restrictions};
pub use elimination::{
    eliminate, eliminate_exact, verify_multipliers, Auxiliary, Elimination, Equation, Equations,
    ExactEquation, ExactEquations, ExactProof, Fact, Proof,
};
pub use formulation::{
    AccountRow, Formulation, PriceMap, Projection, ProjectionError, ReducedFormulation,
    SolverChanges, SolverInputs, UnitPrice,
};
pub use membership::Membership;
pub use model::{
    substitute, Axes, DecisionId, Declarations, DomainRun, Effect, Model, Objective,
    ObjectiveSense, ParametricFormulation, PriceError, ProjectionPair, RegisteredModel,
    RelationAxes, RelationId, Sense,
};
pub use recovery::{restore, restore_exact, Inverse, Pivot, RecoveryPlan};
pub use reduction::Reduction;
pub use registration::{merge_rows, Dependencies, RowEdit};
pub use registry::Registry;
pub use selector::Selector;
pub use session::SolverSession;
pub use solver::{BoundRecord, SolverColumns, SolverRows, TransferError, TransferLimits};
pub use sparse::{PackedSparse, Sparse};
pub use sparse_plan::SparsePlan;
pub use sparse_storage::{Indices, PackedNumbers};
pub use storage::{Owner, Payload, Snapshot, StorageError};
pub use symbolic::{
    bind_coefficients, bind_snapshots, binding_order, Arithmetic, BindingError, Bindings,
    Expression, ExpressionNode, InputId, Resolved,
};

mod equality;
pub use equality::{EqualityRegion, EqualitySystem};

mod declared;
pub use declared::{finite_point, DeclaredRow, PlainRows, RowSelection};
