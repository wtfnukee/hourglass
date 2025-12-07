use crate::config::{Backend, Scenario, WarmupConfig};
use crate::error::{HourglassError, Result};
use crate::metrics::InferenceMetrics;
use std::path::PathBuf;

#[cfg(feature = "llama-cpp")]
use crate::metrics::calculate_itl_stats;
#[cfg(feature = "llama-cpp")]
use std::time::Instant;

#[cfg(feature = "llama-cpp")]
use llama_cpp_2::{
    llama_backend::LlamaBackend,
    model::{LlamaModel, params::LlamaModelParams},
};

pub struct LlamaRunner {
    model_path: PathBuf,
    backend: Backend,
    context_params: ContextParams,
    #[cfg(feature = "llama-cpp")]
    loaded_state: Option<LoadedState>,
}

#[cfg(feature = "llama-cpp")]
struct LoadedState {
    _backend: LlamaBackend,
    model: LlamaModel,
}

#[derive(Debug, Clone)]
pub struct ContextParams {
    pub n_ctx: usize,
    pub n_batch: usize,
    pub n_threads: usize,
    pub n_gpu_layers: usize,
}

impl LlamaRunner {
    pub fn new(model_path: PathBuf, backend: Backend, params: ContextParams) -> Result<Self> {
        // Reduce llama.cpp verbosity by disabling logs
        #[cfg(feature = "llama-cpp")]
        {
            llama_cpp_2::send_logs_to_tracing(
                llama_cpp_2::LogOptions::default().with_logs_enabled(false),
            );
        }

        Ok(Self {
            model_path,
            backend,
            context_params: params,
            #[cfg(feature = "llama-cpp")]
            loaded_state: None,
        })
    }

    pub fn load_model(&mut self) -> Result<()> {
        // Verify model file exists
        if !self.model_path.exists() {
            return Err(HourglassError::ModelLoad(format!(
                "Model file not found: {}",
                self.model_path.display()
            )));
        }

        tracing::info!("Loading model from: {}", self.model_path.display());
        tracing::info!("Backend: {:?}", self.backend);
        tracing::info!("Context size: {}", self.context_params.n_ctx);
        tracing::info!("GPU layers: {}", self.context_params.n_gpu_layers);

        #[cfg(feature = "llama-cpp")]
        {
            use std::pin::pin;

            let backend = LlamaBackend::init()
                .map_err(|e| HourglassError::ModelLoad(format!("Failed to init backend: {}", e)))?;

            let model_params = LlamaModelParams::default()
                .with_n_gpu_layers(self.context_params.n_gpu_layers as u32);
            let model_params = pin!(model_params);

            let model = LlamaModel::load_from_file(&backend, &self.model_path, &model_params)
                .map_err(|e| HourglassError::ModelLoad(format!("Failed to load model: {}", e)))?;

            tracing::info!("Model loaded successfully");
            tracing::info!("Vocab size: {}", model.n_vocab());

            // Store the loaded model and backend
            self.loaded_state = Some(LoadedState {
                _backend: backend,
                model,
            });
        }

        Ok(())
    }

    pub fn warmup(&mut self, config: &WarmupConfig) -> Result<()> {
        if !config.enabled {
            return Ok(());
        }

        tracing::info!("Running warmup: {} iterations", config.iterations);

        #[cfg(feature = "llama-cpp")]
        {
            use llama_cpp_2::{
                context::params::LlamaContextParams, llama_batch::LlamaBatch, model::AddBos,
            };

            let state = self
                .loaded_state
                .as_ref()
                .ok_or_else(|| HourglassError::Inference("Model not loaded".to_string()))?;

            for i in 0..config.iterations {
                tracing::trace!("Warmup iteration {}/{}", i + 1, config.iterations);

                let ctx_params = LlamaContextParams::default()
                    .with_n_ctx(std::num::NonZeroU32::new(512))
                    .with_n_batch(512)
                    .with_n_threads(self.context_params.n_threads as i32)
                    .with_n_threads_batch(self.context_params.n_threads as i32);

                let mut context = state
                    .model
                    .new_context(&state._backend, ctx_params)
                    .map_err(|e| {
                        HourglassError::Inference(format!("Context creation failed: {}", e))
                    })?;

                let prompt = "Hello";
                let tokens = state
                    .model
                    .str_to_token(prompt, AddBos::Always)
                    .map_err(|e| {
                        HourglassError::Inference(format!("Tokenization failed: {}", e))
                    })?;

                let mut batch = LlamaBatch::new(512, 1);
                for (i, &token) in tokens.iter().enumerate() {
                    batch.add(token, i as i32, &[0], false).map_err(|e| {
                        HourglassError::Inference(format!("Batch add failed: {}", e))
                    })?;
                }

                context
                    .decode(&mut batch)
                    .map_err(|e| HourglassError::Inference(format!("Decode failed: {}", e)))?;
            }
        }

        Ok(())
    }

    pub fn run_scenario(&mut self, scenario: &Scenario) -> Result<InferenceMetrics> {
        tracing::info!("Running scenario: {}", scenario.name);
        self.run_scenario_impl(scenario)
    }

    fn run_scenario_impl(&self, scenario: &Scenario) -> Result<InferenceMetrics> {
        #[cfg(not(feature = "llama-cpp"))]
        {
            let _ = scenario; // Suppress unused warning
            return Err(HourglassError::Inference(
                "llama-cpp feature not enabled. Build with --features llama-cpp".to_string(),
            ));
        }

        #[cfg(feature = "llama-cpp")]
        {
            use llama_cpp_2::{
                context::params::LlamaContextParams, llama_batch::LlamaBatch, model::AddBos,
                token::data_array::LlamaTokenDataArray,
            };

            let state = self
                .loaded_state
                .as_ref()
                .ok_or_else(|| HourglassError::Inference("Model not loaded".to_string()))?;

            tracing::debug!("Running scenario: {}", scenario.name);

            let ctx_params = LlamaContextParams::default()
                .with_n_ctx(std::num::NonZeroU32::new(self.context_params.n_ctx as u32))
                .with_n_batch(self.context_params.n_batch as u32)
                .with_n_threads(self.context_params.n_threads as i32)
                .with_n_threads_batch(self.context_params.n_threads as i32);

            let mut context = state
                .model
                .new_context(&state._backend, ctx_params)
                .map_err(|e| {
                    HourglassError::Inference(format!("Context creation failed: {}", e))
                })?;

            context.clear_kv_cache();

            // Generate prompt
            let prompt = generate_prompt(scenario.prompt_tokens);

            // Tokenize prompt
            let tokens = state
                .model
                .str_to_token(&prompt, AddBos::Always)
                .map_err(|e| HourglassError::Inference(format!("Tokenization failed: {}", e)))?;

            let prompt_tokens = tokens.len();
            tracing::debug!("Prompt tokenized to {} tokens", prompt_tokens);

            let start_time = Instant::now();

            // Process prompt (prefill)
            let prompt_eval_start = Instant::now();

            // Process tokens in batches if prompt is larger than batch size
            let batch_size = self.context_params.n_batch;
            let mut batch = LlamaBatch::new(batch_size, 1);

            for chunk_start in (0..tokens.len()).step_by(batch_size) {
                batch.clear();
                let chunk_end = (chunk_start + batch_size).min(tokens.len());

                for i in chunk_start..chunk_end {
                    let token = tokens[i];
                    let is_last = i == tokens.len() - 1;
                    batch.add(token, i as i32, &[0], is_last).map_err(|e| {
                        HourglassError::Inference(format!("Batch add failed: {}", e))
                    })?;
                }

                context.decode(&mut batch).map_err(|e| {
                    HourglassError::Inference(format!("Prompt decode failed: {}", e))
                })?;
            }

            let prompt_eval_duration = prompt_eval_start.elapsed();
            let ttft_ms = prompt_eval_duration.as_secs_f64() * 1000.0;

            // Generate tokens
            let mut generated_tokens = Vec::new();
            let mut itl_samples = Vec::new();

            for i in 0..scenario.generate_tokens {
                // Get logits and sample using greedy sampling
                let candidates = context.candidates();
                let mut candidates_p = LlamaTokenDataArray::from_iter(candidates, false);
                let new_token = candidates_p.sample_token_greedy();

                generated_tokens.push(new_token);

                // Start timing BEFORE decode (this is the actual generation work)
                let token_start = Instant::now();

                // Prepare for next token
                batch.clear();
                batch
                    .add(new_token, (prompt_tokens + i) as i32, &[0], true)
                    .map_err(|e| HourglassError::Inference(format!("Batch add failed: {}", e)))?;

                // Decode to compute logits for next token (this is the expensive operation)
                context.decode(&mut batch).map_err(|e| {
                    HourglassError::Inference(format!("Token decode failed: {}", e))
                })?;

                // Measure time AFTER decode completes
                let token_duration = token_start.elapsed();
                let itl_ms = token_duration.as_secs_f64() * 1000.0;
                itl_samples.push(itl_ms);
            }

            let total_time = start_time.elapsed();
            let ttlt_ms = total_time.as_secs_f64() * 1000.0;

            let generated_count = generated_tokens.len();

            // Calculate statistics
            let (itl_mean_ms, itl_median_ms, itl_p95_ms, itl_p99_ms) =
                calculate_itl_stats(&itl_samples);

            let prompt_eval_tps = if ttft_ms > 0.0 {
                (prompt_tokens as f64 / ttft_ms) * 1000.0
            } else {
                0.0
            };

            let total_generation_time: f64 = itl_samples.iter().sum();
            let eval_tps = if total_generation_time > 0.0 {
                (generated_count as f64 / total_generation_time) * 1000.0
            } else {
                0.0
            };

            tracing::info!("Generated {} tokens", generated_count);
            tracing::info!("TTFT: {:.2} ms", ttft_ms);
            tracing::info!("Generation speed: {:.2} tokens/s", eval_tps);

            Ok(InferenceMetrics {
                ttft_ms,
                itl_mean_ms,
                itl_median_ms,
                itl_p95_ms,
                itl_p99_ms,
                ttlt_ms,
                prompt_eval_tps,
                eval_tps,
                prompt_tokens,
                generated_tokens: generated_count,
                total_tokens: prompt_tokens + generated_count,
                itl_samples_ms: Some(itl_samples),
            })
        }
    }
}

#[cfg(feature = "llama-cpp")]
fn generate_prompt(target_tokens: usize) -> String {
    // Generate a prompt that approximates the target token count
    // Rough estimate: 1 token ~= 4 characters for English text
    let target_chars = target_tokens * 4;

    let template = "You are a helpful AI assistant. Please provide a detailed and comprehensive answer to the following question: ";
    let question = "What are the key factors to consider when optimizing machine learning models for deployment on edge devices with limited computational resources?";
    let padding =
        "This is important context that helps provide background information for the question. "
            .repeat(target_chars / 100);

    format!("{}{}{}", template, padding, question)
}
