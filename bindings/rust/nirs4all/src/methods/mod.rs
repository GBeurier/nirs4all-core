pub const UPSTREAM_KEY: &str = "methods";
pub mod contracts;
pub use contracts::*;
pub mod controllers;
pub use controllers::*;
pub mod facets;
pub use facets::*;

#[cfg(feature = "methods-linked")]
mod linkage;
pub mod replay;
pub use replay::*;
pub mod robustness;
mod runtime_config;
pub use runtime_config::{MethodsRuntime, MethodsRuntimeIdentity, MethodsRuntimeLinkage};
#[cfg(test)]
#[path = "../../tests/support/methods.rs"]
mod test_runtime;
