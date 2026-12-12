//! Shared ownership of versioned payloads and checked, fixed selectors.
//!
//! No Python objects or callbacks live in the core. IDs are append-only
//! positions; references never point into a vector that can reallocate.

mod affine;
mod affine_storage;
mod coordinates;
mod domain;
mod membership;
mod reduction;
mod selector;
mod sparse;
mod sparse_storage;
mod storage;

pub use affine::{Affine, AlgebraError, Number, Row, Term};
pub use affine_storage::NumberBuffer;
pub use coordinates::Coordinates;
pub use membership::Membership;
pub use reduction::Reduction;
pub use selector::Selector;
pub use sparse::{PackedSparse, Sparse};
pub use sparse_storage::{Indices, PackedNumbers};
pub use storage::{Owner, Payload, Snapshot, StorageError};
