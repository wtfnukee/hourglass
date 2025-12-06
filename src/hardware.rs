use crate::config::Backend;
use crate::error::{HourglassError, Result};
use serde::{Deserialize, Serialize};
use std::process::Command;
use sysinfo::{CpuRefreshKind, MemoryRefreshKind, RefreshKind, System};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub platform: String,
    pub architecture: String,
    pub cpu: CpuInfo,
    pub memory: MemoryInfo,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu: Option<GpuInfo>,
    pub detected_backend: DetectedBackend,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpuInfo {
    pub brand: String,
    pub cores_physical: usize,
    pub cores_logical: usize,
    pub frequency_mhz: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryInfo {
    pub total_mb: u64,
    pub available_mb: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuInfo {
    pub name: String,
    pub vram_mb: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compute_capability: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub driver_version: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum DetectedBackend {
    Cpu,
    Cuda,
    Metal,
    Vulkan,
}

pub fn detect_hardware() -> Result<HardwareProfile> {
    let platform = std::env::consts::OS.to_string();
    let architecture = std::env::consts::ARCH.to_string();

    let mut sys = System::new_with_specifics(
        RefreshKind::new()
            .with_cpu(CpuRefreshKind::everything())
            .with_memory(MemoryRefreshKind::everything()),
    );
    sys.refresh_cpu_all();
    sys.refresh_memory();

    let cpu = detect_cpu(&sys)?;
    let memory = detect_memory(&sys);
    let gpu = detect_gpu(&platform, &architecture);
    let detected_backend = determine_backend(&gpu, &platform);

    Ok(HardwareProfile {
        platform,
        architecture,
        cpu,
        memory,
        gpu,
        detected_backend,
    })
}

fn detect_cpu(sys: &System) -> Result<CpuInfo> {
    let cpus = sys.cpus();
    if cpus.is_empty() {
        return Err(HourglassError::HardwareDetection(
            "No CPU information available".to_string(),
        ));
    }

    let brand = cpus[0].brand().to_string();
    let cores_logical = sys.cpus().len();
    let cores_physical = sys.physical_core_count().unwrap_or(cores_logical);
    let frequency_mhz = cpus[0].frequency();

    Ok(CpuInfo {
        brand,
        cores_physical,
        cores_logical,
        frequency_mhz,
    })
}

fn detect_memory(sys: &System) -> MemoryInfo {
    let total_mb = sys.total_memory() / 1024 / 1024;
    let available_mb = sys.available_memory() / 1024 / 1024;

    MemoryInfo {
        total_mb,
        available_mb,
    }
}

fn detect_gpu(platform: &str, architecture: &str) -> Option<GpuInfo> {
    // Try NVIDIA first
    if let Some(gpu) = detect_nvidia_gpu() {
        return Some(gpu);
    }

    // Try Apple Silicon
    if platform == "macos"
        && (architecture == "aarch64" || architecture == "arm64")
        && let Some(gpu) = detect_metal_gpu()
    {
        return Some(gpu);
    }

    None
}

fn detect_nvidia_gpu() -> Option<GpuInfo> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,compute_cap,driver_version",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;

    if !output.status.success() {
        return None;
    }

    let output_str = String::from_utf8(output.stdout).ok()?;
    let line = output_str.lines().next()?;
    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();

    if parts.len() < 4 {
        return None;
    }

    let name = parts[0].to_string();
    let vram_mb = parts[1].parse::<u64>().ok()?;
    let compute_capability = Some(parts[2].to_string());
    let driver_version = Some(parts[3].to_string());

    Some(GpuInfo {
        name,
        vram_mb,
        compute_capability,
        driver_version,
    })
}

fn detect_metal_gpu() -> Option<GpuInfo> {
    let output = Command::new("system_profiler")
        .args(["SPDisplaysDataType", "-json"])
        .output()
        .ok()?;

    if !output.status.success() {
        return None;
    }

    let output_str = String::from_utf8(output.stdout).ok()?;

    // Simple parsing - look for chipset model
    if let Some(start) = output_str.find("\"chipset_model\" : \"") {
        let start_idx = start + "\"chipset_model\" : \"".len();
        if let Some(end) = output_str[start_idx..].find('"') {
            let name = output_str[start_idx..start_idx + end].to_string();

            // Apple Silicon GPUs share memory with CPU
            // We'll estimate based on system memory
            let mut sys = System::new_with_specifics(
                RefreshKind::new().with_memory(MemoryRefreshKind::everything()),
            );
            sys.refresh_memory();
            let vram_mb = sys.total_memory() / 1024 / 1024;

            return Some(GpuInfo {
                name,
                vram_mb,
                compute_capability: None,
                driver_version: None,
            });
        }
    }

    None
}

fn determine_backend(gpu: &Option<GpuInfo>, platform: &str) -> DetectedBackend {
    if let Some(gpu_info) = gpu {
        if gpu_info.compute_capability.is_some() {
            return DetectedBackend::Cuda;
        }
        if platform == "macos" {
            return DetectedBackend::Metal;
        }
    }

    DetectedBackend::Cpu
}

impl DetectedBackend {
    pub fn to_backend(&self, device_id: usize) -> Backend {
        match self {
            DetectedBackend::Cpu => Backend::Cpu,
            DetectedBackend::Cuda => Backend::Cuda { device_id },
            DetectedBackend::Metal => Backend::Metal,
            DetectedBackend::Vulkan => Backend::Vulkan { device_id },
        }
    }
}
