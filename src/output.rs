use crate::config::ModelConfig;
use crate::error::Result;
use crate::hardware::HardwareProfile;
use crate::metrics::BenchmarkResult;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkOutput {
    pub metadata: BenchmarkMetadata,
    pub results: Vec<BenchmarkResult>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkMetadata {
    pub hourglass_version: String,
    pub timestamp: DateTime<Utc>,
    pub hardware: HardwareProfile,
    pub model: ModelInfo,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub name: String,
    pub architecture: String,
    pub quantization: String,
    pub file_size_mb: u64,
}

impl BenchmarkOutput {
    pub fn new(
        hardware: HardwareProfile,
        model_config: &ModelConfig,
        results: Vec<BenchmarkResult>,
    ) -> Result<Self> {
        let model_info = Self::build_model_info(model_config)?;

        Ok(Self {
            metadata: BenchmarkMetadata {
                hourglass_version: env!("CARGO_PKG_VERSION").to_string(),
                timestamp: Utc::now(),
                hardware,
                model: model_info,
            },
            results,
        })
    }

    fn build_model_info(config: &ModelConfig) -> Result<ModelInfo> {
        let name = config.name.clone().unwrap_or_else(|| {
            config
                .path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown")
                .to_string()
        });

        let architecture = match &config.architecture {
            crate::config::Architecture::Dense { params_b } => {
                format!("Dense ({:.1}B parameters)", params_b)
            }
            crate::config::Architecture::MoE {
                total_experts,
                active_experts,
                params_b,
            } => {
                format!(
                    "MoE ({}/{} experts, {:.1}B parameters)",
                    active_experts, total_experts, params_b
                )
            }
        };

        let quantization = config.quantization.to_string();

        let file_size_mb = if config.path.exists() {
            std::fs::metadata(&config.path)?.len() / 1024 / 1024
        } else {
            0
        };

        Ok(ModelInfo {
            name,
            architecture,
            quantization,
            file_size_mb,
        })
    }

    pub fn write(&self, path: Option<PathBuf>) -> Result<()> {
        let json = serde_json::to_string_pretty(self)?;

        if let Some(path) = path {
            std::fs::write(&path, json)?;
            tracing::info!("Results written to: {}", path.display());
        } else {
            println!("{}", json);
        }

        Ok(())
    }

    pub fn write_summary(&self) {
        println!("\n{}", "=".repeat(60));
        println!("Hourglass Benchmark Results");
        println!("{}", "=".repeat(60));

        println!("\nModel: {}", self.metadata.model.name);
        println!("Architecture: {}", self.metadata.model.architecture);
        println!("Quantization: {}", self.metadata.model.quantization);
        println!("File Size: {} MB", self.metadata.model.file_size_mb);

        println!("\nHardware:");
        println!(
            "  Platform: {} ({})",
            self.metadata.hardware.platform, self.metadata.hardware.architecture
        );
        println!("  CPU: {}", self.metadata.hardware.cpu.brand);
        println!(
            "  Cores: {} physical / {} logical",
            self.metadata.hardware.cpu.cores_physical, self.metadata.hardware.cpu.cores_logical
        );
        println!("  Memory: {} MB", self.metadata.hardware.memory.total_mb);

        if let Some(gpu) = &self.metadata.hardware.gpu {
            println!("  GPU: {}", gpu.name);
            println!("  VRAM: {} MB", gpu.vram_mb);
        }

        println!("\nResults:");
        println!("{}", "-".repeat(60));

        for result in &self.results {
            println!("\nScenario: {}", result.scenario);
            println!("  Inference:");
            println!("    TTFT: {:.2} ms", result.inference.ttft_ms);
            println!("    ITL (mean): {:.2} ms", result.inference.itl_mean_ms);
            println!("    ITL (p95): {:.2} ms", result.inference.itl_p95_ms);
            println!(
                "    Prompt eval: {:.2} tokens/s",
                result.inference.prompt_eval_tps
            );
            println!("    Generation: {:.2} tokens/s", result.inference.eval_tps);

            println!("  System:");
            println!("    RAM peak: {:.0} MB", result.system.ram_peak_mb);
            println!("    CPU peak: {:.1}%", result.system.cpu_peak_percent);

            if let Some(temp) = result.system.cpu_temp_max_c {
                println!("    CPU temp max: {:.1}°C", temp);
            }

            println!("  Usability:");
            println!(
                "    Chat: {}",
                if result.usability.acceptable_for_chat {
                    "✓"
                } else {
                    "✗"
                }
            );
            println!(
                "    Completion: {}",
                if result.usability.acceptable_for_completion {
                    "✓"
                } else {
                    "✗"
                }
            );
            println!(
                "    Batch: {}",
                if result.usability.acceptable_for_batch {
                    "✓"
                } else {
                    "✗"
                }
            );
            println!(
                "    Thermal stable: {}",
                if result.usability.thermal_stable {
                    "✓"
                } else {
                    "✗"
                }
            );
            println!(
                "    Memory stable: {}",
                if result.usability.memory_stable {
                    "✓"
                } else {
                    "✗"
                }
            );
        }

        println!("\n{}", "=".repeat(60));
    }
}
