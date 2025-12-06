use crate::config::MonitoringConfig;
use crate::error::Result;
use crate::metrics::{SystemMetrics, SystemSnapshot};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use sysinfo::{CpuRefreshKind, MemoryRefreshKind, RefreshKind, System};
use tokio::sync::Mutex;
use tokio::time::{Duration, sleep};

pub struct SystemMonitor {
    config: MonitoringConfig,
    samples: Arc<Mutex<Vec<SystemSnapshot>>>,
    stop_signal: Arc<AtomicBool>,
    start_time: SystemTime,
}

impl SystemMonitor {
    pub fn new(config: MonitoringConfig) -> Self {
        Self {
            config,
            samples: Arc::new(Mutex::new(Vec::new())),
            stop_signal: Arc::new(AtomicBool::new(false)),
            start_time: SystemTime::now(),
        }
    }

    pub async fn start(&mut self) -> Result<()> {
        self.start_time = SystemTime::now();
        self.stop_signal.store(false, Ordering::Relaxed);

        // Clear previous samples
        {
            let mut samples_guard = self.samples.lock().await;
            samples_guard.clear();
        }

        let samples = Arc::clone(&self.samples);
        let stop_signal = Arc::clone(&self.stop_signal);
        let interval_ms = self.config.sample_interval_ms;
        let enable_thermal = self.config.enable_thermal;

        tokio::spawn(async move {
            let mut sys = System::new_with_specifics(
                RefreshKind::new()
                    .with_cpu(CpuRefreshKind::everything())
                    .with_memory(MemoryRefreshKind::everything()),
            );

            while !stop_signal.load(Ordering::Relaxed) {
                sys.refresh_cpu_all();
                sys.refresh_memory();

                let snapshot = collect_snapshot(&sys, enable_thermal);

                let mut samples_guard = samples.lock().await;
                samples_guard.push(snapshot);
                drop(samples_guard);

                sleep(Duration::from_millis(interval_ms)).await;
            }
        });

        // Give the monitoring task time to start
        sleep(Duration::from_millis(10)).await;

        Ok(())
    }

    pub async fn stop(&mut self) -> SystemMetrics {
        self.stop_signal.store(true, Ordering::Relaxed);

        // Give time for final sample
        sleep(Duration::from_millis(self.config.sample_interval_ms + 50)).await;

        let samples_guard = self.samples.lock().await;
        let samples = samples_guard.clone();
        drop(samples_guard);

        self.aggregate_metrics(samples)
    }

    fn aggregate_metrics(&self, samples: Vec<SystemSnapshot>) -> SystemMetrics {
        if samples.is_empty() {
            return SystemMetrics {
                ram_peak_mb: 0.0,
                ram_mean_mb: 0.0,
                vram_peak_mb: None,
                vram_mean_mb: None,
                cpu_peak_percent: 0.0,
                cpu_mean_percent: 0.0,
                gpu_peak_percent: None,
                gpu_mean_percent: None,
                cpu_temp_max_c: None,
                cpu_temp_mean_c: None,
                gpu_temp_max_c: None,
                gpu_temp_mean_c: None,
                power_mean_watts: None,
                power_total_joules: None,
                throttle_events: 0,
                memory_pressure_events: 0,
                samples: Some(samples),
            };
        }

        let ram_values: Vec<f64> = samples.iter().map(|s| s.ram_used_mb).collect();
        let cpu_values: Vec<f64> = samples.iter().map(|s| s.cpu_percent).collect();

        let ram_peak_mb = ram_values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let ram_mean_mb = ram_values.iter().sum::<f64>() / ram_values.len() as f64;

        let cpu_peak_percent = cpu_values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let cpu_mean_percent = cpu_values.iter().sum::<f64>() / cpu_values.len() as f64;

        // VRAM
        let vram_values: Vec<f64> = samples.iter().filter_map(|s| s.vram_used_mb).collect();
        let (vram_peak_mb, vram_mean_mb) = if !vram_values.is_empty() {
            let peak = vram_values
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let mean = vram_values.iter().sum::<f64>() / vram_values.len() as f64;
            (Some(peak), Some(mean))
        } else {
            (None, None)
        };

        // GPU utilization
        let gpu_values: Vec<f64> = samples.iter().filter_map(|s| s.gpu_percent).collect();
        let (gpu_peak_percent, gpu_mean_percent) = if !gpu_values.is_empty() {
            let peak = gpu_values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mean = gpu_values.iter().sum::<f64>() / gpu_values.len() as f64;
            (Some(peak), Some(mean))
        } else {
            (None, None)
        };

        // CPU temperature
        let cpu_temp_values: Vec<f64> = samples.iter().filter_map(|s| s.cpu_temp_c).collect();
        let (cpu_temp_max_c, cpu_temp_mean_c) = if !cpu_temp_values.is_empty() {
            let max = cpu_temp_values
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let mean = cpu_temp_values.iter().sum::<f64>() / cpu_temp_values.len() as f64;
            (Some(max), Some(mean))
        } else {
            (None, None)
        };

        // GPU temperature
        let gpu_temp_values: Vec<f64> = samples.iter().filter_map(|s| s.gpu_temp_c).collect();
        let (gpu_temp_max_c, gpu_temp_mean_c) = if !gpu_temp_values.is_empty() {
            let max = gpu_temp_values
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let mean = gpu_temp_values.iter().sum::<f64>() / gpu_temp_values.len() as f64;
            (Some(max), Some(mean))
        } else {
            (None, None)
        };

        // Power
        let power_values: Vec<f64> = samples.iter().filter_map(|s| s.power_watts).collect();
        let (power_mean_watts, power_total_joules) = if !power_values.is_empty() {
            let mean = power_values.iter().sum::<f64>() / power_values.len() as f64;

            // Calculate total energy (joules)
            // Energy = average power * time
            let duration_secs = if samples.len() > 1 {
                let first_ts = samples[0].timestamp_ms;
                let last_ts = samples[samples.len() - 1].timestamp_ms;
                (last_ts - first_ts) as f64 / 1000.0
            } else {
                0.0
            };
            let total_joules = mean * duration_secs;

            (Some(mean), Some(total_joules))
        } else {
            (None, None)
        };

        let throttle_events = detect_throttling(&samples);
        let memory_pressure_events = detect_memory_pressure(&samples);

        SystemMetrics {
            ram_peak_mb,
            ram_mean_mb,
            vram_peak_mb,
            vram_mean_mb,
            cpu_peak_percent,
            cpu_mean_percent,
            gpu_peak_percent,
            gpu_mean_percent,
            cpu_temp_max_c,
            cpu_temp_mean_c,
            gpu_temp_max_c,
            gpu_temp_mean_c,
            power_mean_watts,
            power_total_joules,
            throttle_events,
            memory_pressure_events,
            samples: Some(samples),
        }
    }
}

fn collect_snapshot(sys: &System, enable_thermal: bool) -> SystemSnapshot {
    let timestamp_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64;

    let ram_used_mb = sys.used_memory() as f64 / 1024.0 / 1024.0;

    // Calculate overall CPU usage
    let cpu_percent = sys.global_cpu_usage() as f64;

    // Try to get CPU temperature (platform-specific)
    let cpu_temp_c = if enable_thermal {
        get_cpu_temperature()
    } else {
        None
    };

    // Platform-specific GPU and power metrics
    let (vram_used_mb, gpu_percent, gpu_temp_c) = get_gpu_metrics();
    let power_watts = get_power_consumption();

    SystemSnapshot {
        timestamp_ms,
        ram_used_mb,
        vram_used_mb,
        cpu_percent,
        gpu_percent,
        cpu_temp_c,
        gpu_temp_c,
        power_watts,
    }
}

fn get_cpu_temperature() -> Option<f64> {
    // Platform-specific temperature reading
    #[cfg(target_os = "linux")]
    {
        // Try to read from thermal zones
        for i in 0..10 {
            let path = format!("/sys/class/thermal/thermal_zone{}/temp", i);
            if let Ok(content) = std::fs::read_to_string(&path) {
                if let Ok(temp_millic) = content.trim().parse::<f64>() {
                    return Some(temp_millic / 1000.0);
                }
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        // macOS doesn't easily expose CPU temperature without third-party tools
        // Would need IOKit or similar
    }

    None
}

/// Get GPU metrics (VRAM, utilization, temperature) based on platform
fn get_gpu_metrics() -> (Option<f64>, Option<f64>, Option<f64>) {
    #[cfg(target_os = "linux")]
    {
        // Try NVIDIA GPU first
        if let Some((vram, util, temp)) = get_nvidia_gpu_metrics() {
            return (Some(vram), Some(util), Some(temp));
        }

        // Try Jetson
        if let Some((vram, util, temp)) = get_jetson_gpu_metrics() {
            return (Some(vram), Some(util), Some(temp));
        }
    }

    #[cfg(target_os = "macos")]
    {
        // Try Metal GPU metrics on macOS
        if let Some((vram, util, temp)) = get_metal_gpu_metrics() {
            return (Some(vram), Some(util), Some(temp));
        }
    }

    (None, None, None)
}

/// Get NVIDIA GPU metrics via nvidia-smi
#[cfg(target_os = "linux")]
fn get_nvidia_gpu_metrics() -> Option<(f64, f64, f64)> {
    use std::process::Command;

    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.used,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;

    if !output.status.success() {
        return None;
    }

    let stdout = String::from_utf8(output.stdout).ok()?;
    let line = stdout.lines().next()?;
    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();

    if parts.len() >= 3 {
        let vram_mb = parts[0].parse::<f64>().ok()?;
        let util_percent = parts[1].parse::<f64>().ok()?;
        let temp_c = parts[2].parse::<f64>().ok()?;
        return Some((vram_mb, util_percent, temp_c));
    }

    None
}

/// Get Jetson GPU metrics via tegrastats
#[cfg(target_os = "linux")]
fn get_jetson_gpu_metrics() -> Option<(f64, f64, f64)> {
    use std::fs;

    // Check if we're on Jetson by looking for tegra-specific files
    if !std::path::Path::new("/sys/devices/gpu.0").exists() {
        return None;
    }

    // Read GPU frequency to estimate utilization
    let gpu_util = if let Ok(cur_freq) =
        fs::read_to_string("/sys/devices/gpu.0/devfreq/57000000.gpu/cur_freq")
    {
        if let Ok(max_freq) = fs::read_to_string("/sys/devices/gpu.0/devfreq/57000000.gpu/max_freq")
        {
            let cur = cur_freq.trim().parse::<f64>().ok()?;
            let max = max_freq.trim().parse::<f64>().ok()?;
            (cur / max) * 100.0
        } else {
            0.0
        }
    } else {
        0.0
    };

    // Read GPU temperature
    let gpu_temp = if let Ok(temp_str) =
        fs::read_to_string("/sys/devices/virtual/thermal/thermal_zone1/temp")
    {
        let temp_millic = temp_str.trim().parse::<f64>().ok()?;
        temp_millic / 1000.0
    } else {
        0.0
    };

    // Jetson shares memory with CPU, so VRAM isn't separately tracked
    Some((0.0, gpu_util, gpu_temp))
}

/// Get Metal GPU metrics on macOS via ioreg
#[cfg(target_os = "macos")]
fn get_metal_gpu_metrics() -> Option<(f64, f64, f64)> {
    use std::process::Command;

    // Try to get GPU info via ioreg
    let output = Command::new("ioreg")
        .args(["-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"])
        .output()
        .ok()?;

    if !output.status.success() {
        return None;
    }

    let stdout = String::from_utf8(output.stdout).ok()?;

    // Parse VRAM usage
    let vram_mb = if let Some(line) = stdout
        .lines()
        .find(|l| l.contains("\"VRAM,totalUsedBytes\""))
    {
        // Extract value: "VRAM,totalUsedBytes" = <number>
        if let Some(value_str) = line.split('=').nth(1) {
            let value_str = value_str.trim().trim_matches(&['<', '>'][..]);
            if let Ok(bytes) = value_str.parse::<u64>() {
                (bytes as f64) / 1024.0 / 1024.0 // Convert to MB
            } else {
                0.0
            }
        } else {
            0.0
        }
    } else {
        0.0
    };

    // GPU utilization and temperature are harder to get on Metal without additional tools
    // For now, return VRAM only
    Some((vram_mb, 0.0, 0.0))
}

/// Get system power consumption based on platform
fn get_power_consumption() -> Option<f64> {
    #[cfg(target_os = "linux")]
    {
        // Try Jetson power monitoring first
        if let Some(power) = get_jetson_power() {
            return Some(power);
        }

        // Try NVIDIA GPU power
        if let Some(power) = get_nvidia_power() {
            return Some(power);
        }
    }

    #[cfg(target_os = "macos")]
    {
        // macOS power monitoring via powermetrics requires sudo
        // We'll try to get it if available
        if let Some(power) = get_macos_power() {
            return Some(power);
        }
    }

    None
}

/// Get power consumption on Jetson via tegrastats
#[cfg(target_os = "linux")]
fn get_jetson_power() -> Option<f64> {
    use std::fs;

    // Jetson Nano/TX2/Xavier/Orin have power rails in /sys
    // Try common power sensor paths
    let power_paths = [
        "/sys/bus/i2c/drivers/ina3221x/1-0040/iio:device0/in_power0_input",
        "/sys/bus/i2c/drivers/ina3221x/1-0041/iio:device1/in_power0_input",
        "/sys/devices/3160000.i2c/i2c-0/0-0040/iio_device/in_power0_input",
    ];

    for path in &power_paths {
        if let Ok(content) = fs::read_to_string(path) {
            if let Ok(power_mw) = content.trim().parse::<f64>() {
                return Some(power_mw / 1000.0); // Convert mW to W
            }
        }
    }

    None
}

/// Get NVIDIA GPU power consumption
#[cfg(target_os = "linux")]
fn get_nvidia_power() -> Option<f64> {
    use std::process::Command;

    let output = Command::new("nvidia-smi")
        .args(["--query-gpu=power.draw", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;

    if !output.status.success() {
        return None;
    }

    let stdout = String::from_utf8(output.stdout).ok()?;
    let power_str = stdout.trim();
    power_str.parse::<f64>().ok()
}

/// Get macOS system power consumption via powermetrics
#[cfg(target_os = "macos")]
fn get_macos_power() -> Option<f64> {
    // powermetrics requires sudo and can hang/block, so we skip it
    // Users can run: sudo powermetrics separately if needed
    // Alternative: Use IOKit directly (requires more complex implementation)
    // For now, power monitoring is disabled on macOS
    None
}

fn detect_throttling(samples: &[SystemSnapshot]) -> usize {
    if samples.len() < 3 {
        return 0;
    }

    let mut throttle_count = 0;

    // Look for sudden CPU utilization drops correlated with high temperature
    for i in 2..samples.len() {
        let prev_cpu = samples[i - 1].cpu_percent;
        let curr_cpu = samples[i].cpu_percent;

        if let (Some(_prev_temp), Some(curr_temp)) =
            (samples[i - 1].cpu_temp_c, samples[i].cpu_temp_c)
        {
            // If CPU usage drops significantly while temperature is high
            if prev_cpu > 80.0 && curr_cpu < prev_cpu * 0.7 && curr_temp > 75.0 {
                throttle_count += 1;
            }
        }
    }

    throttle_count
}

fn detect_memory_pressure(samples: &[SystemSnapshot]) -> usize {
    if samples.is_empty() {
        return 0;
    }

    let mut pressure_count = 0;

    // Get total memory from sysinfo
    let mut sys =
        System::new_with_specifics(RefreshKind::new().with_memory(MemoryRefreshKind::everything()));
    sys.refresh_memory();
    let total_mb = sys.total_memory() as f64 / 1024.0 / 1024.0;

    for sample in samples {
        let used_percent = (sample.ram_used_mb / total_mb) * 100.0;

        // Memory pressure if using > 90% of total memory
        if used_percent > 90.0 {
            pressure_count += 1;
        }
    }

    pressure_count
}
