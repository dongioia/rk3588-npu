pub const PROJECT_NAME: &str = env!("RKNPU_PROJECT_NAME");

pub mod api;
pub mod bench;
#[path = "bonsai_session.rs"]
pub mod bonsai;
pub mod cli;
pub mod engine;
#[cfg(feature = "inkling-cpu")]
pub use rk_inkling_cpu as inkling;
pub mod input;
pub mod layers;
pub mod model;
pub mod npu;
pub mod ops;
pub mod ppl;
pub mod progress;
pub mod sampling;
pub mod speculative;
pub mod text;
pub mod tui;
pub mod validation;
pub mod vision;
