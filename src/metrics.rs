use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkResult {
    pub scenario: String,
    pub inference: InferenceMetrics,
    pub system: SystemMetrics,
    pub usability: UsabilityMetrics,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceMetrics {
    // Latency (milliseconds)
    pub ttft_ms: f64,
    pub itl_mean_ms: f64,
    pub itl_median_ms: f64,
    pub itl_p95_ms: f64,
    pub itl_p99_ms: f64,
    pub ttlt_ms: f64,

    // Throughput (tokens/second)
    pub prompt_eval_tps: f64,
    pub eval_tps: f64,

    // Tokens
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub total_tokens: usize,

    // Raw samples
    #[serde(skip_serializing_if = "Option::is_none")]
    pub itl_samples_ms: Option<Vec<f64>>,
}

impl InferenceMetrics {
    pub fn calculate_usability(&self, system: &SystemMetrics) -> UsabilityMetrics {
        let tokens_per_watt = if let Some(power) = system.power_mean_watts {
            if power > 0.0 {
                Some(self.eval_tps / power)
            } else {
                None
            }
        } else {
            None
        };

        let tokens_per_joule = if let Some(total_joules) = system.power_total_joules {
            if total_joules > 0.0 {
                Some(self.generated_tokens as f64 / total_joules)
            } else {
                None
            }
        } else {
            None
        };

        let acceptable_for_chat = self.eval_tps >= 2.0;
        let acceptable_for_completion = self.eval_tps >= 5.0;
        let acceptable_for_batch = self.eval_tps >= 20.0;

        // Calculate coefficient of variation for performance variance
        let performance_variance = if let Some(samples) = &self.itl_samples_ms {
            if !samples.is_empty() {
                let mean = samples.iter().sum::<f64>() / samples.len() as f64;
                let variance =
                    samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / samples.len() as f64;
                let std_dev = variance.sqrt();
                if mean > 0.0 { std_dev / mean } else { 0.0 }
            } else {
                0.0
            }
        } else {
            0.0
        };

        let thermal_stable = system.throttle_events == 0;
        let memory_stable = system.memory_pressure_events == 0;

        UsabilityMetrics {
            tokens_per_watt,
            tokens_per_joule,
            acceptable_for_chat,
            acceptable_for_completion,
            acceptable_for_batch,
            performance_variance,
            thermal_stable,
            memory_stable,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemMetrics {
    // Memory (MB)
    pub ram_peak_mb: f64,
    pub ram_mean_mb: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_peak_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_mean_mb: Option<f64>,

    // CPU/GPU utilization (percent)
    pub cpu_peak_percent: f64,
    pub cpu_mean_percent: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_peak_percent: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_mean_percent: Option<f64>,

    // Thermal (Celsius)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_temp_max_c: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_temp_mean_c: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_temp_max_c: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_temp_mean_c: Option<f64>,

    // Power (Watts)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub power_mean_watts: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub power_total_joules: Option<f64>,

    // Events
    pub throttle_events: usize,
    pub memory_pressure_events: usize,

    // Raw samples (optional)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub samples: Option<Vec<SystemSnapshot>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemSnapshot {
    pub timestamp_ms: u64,
    pub ram_used_mb: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_used_mb: Option<f64>,
    pub cpu_percent: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_percent: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_temp_c: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_temp_c: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub power_watts: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UsabilityMetrics {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_per_watt: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_per_joule: Option<f64>,

    // Thresholds
    pub acceptable_for_chat: bool,
    pub acceptable_for_completion: bool,
    pub acceptable_for_batch: bool,

    // Stability
    pub performance_variance: f64,
    pub thermal_stable: bool,
    pub memory_stable: bool,
}

/// Calculate percentile from sorted data
pub fn calculate_percentile(sorted_data: &[f64], percentile: f64) -> f64 {
    if sorted_data.is_empty() {
        return 0.0;
    }

    let index = (percentile / 100.0 * (sorted_data.len() - 1) as f64).round() as usize;
    sorted_data[index.min(sorted_data.len() - 1)]
}

/// Calculate statistics from inter-token latency samples
pub fn calculate_itl_stats(itl_samples: &[f64]) -> (f64, f64, f64, f64) {
    if itl_samples.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }

    let mut sorted = itl_samples.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let mean = sorted.iter().sum::<f64>() / sorted.len() as f64;
    let median = calculate_percentile(&sorted, 50.0);
    let p95 = calculate_percentile(&sorted, 95.0);
    let p99 = calculate_percentile(&sorted, 99.0);

    (mean, median, p95, p99)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_calculate_percentile() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        assert_eq!(calculate_percentile(&data, 0.0), 1.0);
        assert_eq!(calculate_percentile(&data, 50.0), 3.0);
        assert_eq!(calculate_percentile(&data, 100.0), 5.0);
    }

    #[test]
    fn test_calculate_itl_stats() {
        let samples = vec![100.0, 150.0, 120.0, 180.0, 110.0];
        let (mean, median, p95, p99) = calculate_itl_stats(&samples);

        assert!((mean - 132.0).abs() < 1.0);
        assert_eq!(median, 120.0);
    }
}
