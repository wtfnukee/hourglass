use crate::error::Result;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BenchmarkConfig {
    pub model: ModelConfig,
    pub scenarios: Vec<Scenario>,
    #[serde(default)]
    pub hardware: Option<HardwareConfig>,
    #[serde(default)]
    pub warmup: WarmupConfig,
    #[serde(default)]
    pub monitoring: MonitoringConfig,
}

impl BenchmarkConfig {
    pub fn from_file(path: &PathBuf) -> Result<Self> {
        let content = std::fs::read_to_string(path)?;
        let config: BenchmarkConfig = serde_yaml::from_str(&content)?;
        Ok(config)
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ModelConfig {
    pub path: PathBuf,
    #[serde(default)]
    pub name: Option<String>,
    pub architecture: Architecture,
    pub quantization: Quantization,
    pub context_length: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Architecture {
    Dense {
        params_b: f64,
    },
    #[serde(rename = "moe")]
    MoE {
        total_experts: usize,
        active_experts: usize,
        params_b: f64,
    },
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq)]
#[allow(non_camel_case_types)]
pub enum Quantization {
    F16,
    Q8_0,
    Q6_K,
    Q5_K_M,
    Q5_0,
    Q4_K_M,
    Q4_0,
    Q3_K_M,
    Q2_K,
}

impl std::fmt::Display for Quantization {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Quantization::F16 => write!(f, "F16"),
            Quantization::Q8_0 => write!(f, "Q8_0"),
            Quantization::Q6_K => write!(f, "Q6_K"),
            Quantization::Q5_K_M => write!(f, "Q5_K_M"),
            Quantization::Q5_0 => write!(f, "Q5_0"),
            Quantization::Q4_K_M => write!(f, "Q4_K_M"),
            Quantization::Q4_0 => write!(f, "Q4_0"),
            Quantization::Q3_K_M => write!(f, "Q3_K_M"),
            Quantization::Q2_K => write!(f, "Q2_K"),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Scenario {
    pub name: String,
    pub prompt_tokens: usize,
    pub generate_tokens: usize,
    #[serde(default)]
    pub context_length: Option<usize>,
    pub use_case: UseCase,
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
}

fn default_batch_size() -> usize {
    512
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum UseCase {
    Chat,
    Completion,
    Rag,
    #[serde(rename = "long_context")]
    LongContext,
    Batch,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct HardwareConfig {
    pub backend: Backend,
    #[serde(default)]
    pub cpu_threads: Option<usize>,
    #[serde(default)]
    pub gpu_layers: Option<usize>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
#[derive(Default)]
pub enum Backend {
    #[default]
    Cpu,
    Cuda {
        #[serde(default)]
        device_id: usize,
    },
    Metal,
    Vulkan {
        #[serde(default)]
        device_id: usize,
    },
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct WarmupConfig {
    #[serde(default = "default_warmup_enabled")]
    pub enabled: bool,
    #[serde(default = "default_warmup_iterations")]
    pub iterations: usize,
    #[serde(default = "default_warmup_tokens")]
    pub tokens: usize,
}

fn default_warmup_enabled() -> bool {
    true
}

fn default_warmup_iterations() -> usize {
    3
}

fn default_warmup_tokens() -> usize {
    128
}

impl Default for WarmupConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            iterations: 3,
            tokens: 128,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MonitoringConfig {
    #[serde(default = "default_sample_interval")]
    pub sample_interval_ms: u64,
    #[serde(default = "default_true")]
    pub enable_thermal: bool,
    #[serde(default = "default_true")]
    pub enable_power: bool,
}

fn default_sample_interval() -> u64 {
    250
}

fn default_true() -> bool {
    true
}

impl Default for MonitoringConfig {
    fn default() -> Self {
        Self {
            sample_interval_ms: 100,
            enable_thermal: true,
            enable_power: true,
        }
    }
}
