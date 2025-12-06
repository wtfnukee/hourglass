pub mod config;
pub mod error;
pub mod hardware;
pub mod metrics;
pub mod monitor;
pub mod output;
pub mod runner;

// Re-export commonly used types
pub use config::{Backend, BenchmarkConfig, ModelConfig, Scenario};
pub use error::{HourglassError, Result};
pub use hardware::{HardwareProfile, detect_hardware};
pub use metrics::{BenchmarkResult, InferenceMetrics, SystemMetrics};
pub use monitor::SystemMonitor;
pub use output::BenchmarkOutput;
pub use runner::{ContextParams, LlamaRunner};
