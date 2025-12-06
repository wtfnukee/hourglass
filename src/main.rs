use clap::{Parser, Subcommand};
use colored::Colorize;
use hourglass::{
    BenchmarkConfig, BenchmarkOutput, BenchmarkResult, ContextParams, LlamaRunner, Result,
    SystemMonitor, detect_hardware,
};
use std::path::PathBuf;
use tracing_subscriber::{EnvFilter, fmt, prelude::*};

#[derive(Parser)]
#[command(name = "hourglass")]
#[command(version, about = "LLM benchmarking for edge devices", long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run benchmark with specified configuration
    Bench {
        /// Path to YAML configuration file
        #[arg(short, long)]
        config: PathBuf,

        /// Output file path for results (JSON)
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Override GPU layers setting
        #[arg(long)]
        gpu_layers: Option<usize>,

        /// Enable verbose logging
        #[arg(short, long)]
        verbose: bool,
    },

    /// Detect and display hardware information
    Hardware,

    /// Validate configuration file
    Validate {
        /// Path to YAML configuration file
        #[arg(short, long)]
        config: PathBuf,
    },
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();

    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("hourglass=info"));

    tracing_subscriber::registry()
        .with(fmt::layer())
        .with(filter)
        .init();

    let result = match cli.command {
        Commands::Bench {
            config,
            output,
            gpu_layers,
            verbose,
        } => run_benchmark(config, output, gpu_layers, verbose).await,
        Commands::Hardware => run_hardware_detection(),
        Commands::Validate { config } => validate_config(config),
    };

    if let Err(e) = result {
        eprintln!("{} {}", "Error:".red().bold(), e);
        std::process::exit(1);
    }
}

async fn run_benchmark(
    config_path: PathBuf,
    output_path: Option<PathBuf>,
    gpu_layers_override: Option<usize>,
    _verbose: bool,
) -> Result<()> {
    println!("{}", "Hourglass LLM Benchmark".cyan().bold());
    println!("{}", "=".repeat(60));

    println!("\n{}", "Loading configuration...".yellow());
    let mut config = BenchmarkConfig::from_file(&config_path)?;

    if let Some(layers) = gpu_layers_override
        && let Some(ref mut hw) = config.hardware
    {
        hw.gpu_layers = Some(layers);
        tracing::info!("Overriding GPU layers to: {}", layers);
    }

    println!("{}", "Detecting hardware...".yellow());
    let hardware = detect_hardware()?;
    println!(
        "  Platform: {} ({})",
        hardware.platform, hardware.architecture
    );
    println!("  CPU: {}", hardware.cpu.brand);
    println!(
        "  Cores: {} physical / {} logical",
        hardware.cpu.cores_physical, hardware.cpu.cores_logical
    );
    println!("  Memory: {} MB", hardware.memory.total_mb);

    if let Some(ref gpu) = hardware.gpu {
        println!("  GPU: {}", gpu.name);
        println!("  VRAM: {} MB", gpu.vram_mb);
    }

    println!("  Backend: {:?}", hardware.detected_backend);

    let backend = if let Some(ref hw_config) = config.hardware {
        hw_config.backend.clone()
    } else {
        hardware.detected_backend.to_backend(0)
    };

    let cpu_threads = config
        .hardware
        .as_ref()
        .and_then(|h| h.cpu_threads)
        .unwrap_or(hardware.cpu.cores_physical);

    let gpu_layers = config
        .hardware
        .as_ref()
        .and_then(|h| h.gpu_layers)
        .unwrap_or(0);

    let context_params = ContextParams {
        n_ctx: config.model.context_length,
        n_batch: 512,
        n_threads: cpu_threads,
        n_gpu_layers: gpu_layers,
    };

    println!("\n{}", "Initializing LLM runner...".yellow());
    let mut runner = LlamaRunner::new(config.model.path.clone(), backend, context_params)?;

    println!("{}", "Loading model...".yellow());
    runner.load_model()?;

    if config.warmup.enabled {
        println!(
            "{} ({} iterations)",
            "Running warmup...".yellow(),
            config.warmup.iterations
        );
        runner.warmup(&config.warmup)?;
    }

    println!("\n{}", "Running benchmark scenarios...".green().bold());
    let mut results = Vec::new();

    for (idx, scenario) in config.scenarios.iter().enumerate() {
        println!(
            "\n{} {}/{}: {}",
            "Scenario".cyan(),
            idx + 1,
            config.scenarios.len(),
            scenario.name.bold()
        );
        println!(
            "  Prompt: {} tokens, Generate: {} tokens",
            scenario.prompt_tokens, scenario.generate_tokens
        );

        let mut monitor = SystemMonitor::new(config.monitoring.clone());
        monitor.start().await?;

        let inference = runner.run_scenario(scenario)?;

        let system = monitor.stop().await;

        let usability = inference.calculate_usability(&system);

        println!("  TTFT: {:.2} ms", inference.ttft_ms);
        println!("  Generation: {:.2} tokens/s", inference.eval_tps);
        println!(
            "  Usability: Chat {} | Completion {} | Batch {}",
            if usability.acceptable_for_chat {
                "✓".green()
            } else {
                "✗".red()
            },
            if usability.acceptable_for_completion {
                "✓".green()
            } else {
                "✗".red()
            },
            if usability.acceptable_for_batch {
                "✓".green()
            } else {
                "✗".red()
            }
        );

        results.push(BenchmarkResult {
            scenario: scenario.name.clone(),
            inference,
            system,
            usability,
        });
    }

    println!("\n{}", "Generating results...".yellow());
    let output = BenchmarkOutput::new(hardware, &config.model, results)?;

    output.write(output_path.clone())?;

    output.write_summary();

    if let Some(path) = output_path {
        println!(
            "\n{} {}",
            "Results saved to:".green().bold(),
            path.display()
        );
    }

    Ok(())
}

fn run_hardware_detection() -> Result<()> {
    println!("{}", "Hardware Detection".cyan().bold());
    println!("{}", "=".repeat(60));

    let hardware = detect_hardware()?;

    println!("\n{}", "System Information:".yellow().bold());
    println!("  Platform: {}", hardware.platform);
    println!("  Architecture: {}", hardware.architecture);

    println!("\n{}", "CPU:".yellow().bold());
    println!("  Brand: {}", hardware.cpu.brand);
    println!("  Physical cores: {}", hardware.cpu.cores_physical);
    println!("  Logical cores: {}", hardware.cpu.cores_logical);
    println!("  Frequency: {} MHz", hardware.cpu.frequency_mhz);

    println!("\n{}", "Memory:".yellow().bold());
    println!("  Total: {} MB", hardware.memory.total_mb);
    println!("  Available: {} MB", hardware.memory.available_mb);

    if let Some(gpu) = hardware.gpu {
        println!("\n{}", "GPU:".yellow().bold());
        println!("  Name: {}", gpu.name);
        println!("  VRAM: {} MB", gpu.vram_mb);

        if let Some(cap) = gpu.compute_capability {
            println!("  Compute capability: {}", cap);
        }

        if let Some(driver) = gpu.driver_version {
            println!("  Driver version: {}", driver);
        }
    } else {
        println!("\n{}", "GPU: Not detected".yellow());
    }

    println!("\n{}", "Detected Backend:".yellow().bold());
    println!("  {:?}", hardware.detected_backend);

    Ok(())
}

fn validate_config(config_path: PathBuf) -> Result<()> {
    println!("{}", "Validating configuration...".cyan().bold());
    println!("{}", "=".repeat(60));

    let config = BenchmarkConfig::from_file(&config_path)?;

    println!("\n{}", "Configuration is valid!".green().bold());
    println!("\n{}", "Model:".yellow());
    println!("  Path: {}", config.model.path.display());
    println!("  Architecture: {:?}", config.model.architecture);
    println!("  Quantization: {:?}", config.model.quantization);
    println!("  Context length: {}", config.model.context_length);

    println!("\n{}", "Scenarios:".yellow());
    for scenario in &config.scenarios {
        println!("  - {}", scenario.name);
        println!("    Prompt: {} tokens", scenario.prompt_tokens);
        println!("    Generate: {} tokens", scenario.generate_tokens);
        println!("    Use case: {:?}", scenario.use_case);
    }

    if let Some(hw) = config.hardware {
        println!("\n{}", "Hardware:".yellow());
        println!("  Backend: {:?}", hw.backend);
        if let Some(threads) = hw.cpu_threads {
            println!("  CPU threads: {}", threads);
        }
        if let Some(layers) = hw.gpu_layers {
            println!("  GPU layers: {}", layers);
        }
    }

    println!("\n{}", "Warmup:".yellow());
    println!("  Enabled: {}", config.warmup.enabled);
    println!("  Iterations: {}", config.warmup.iterations);
    println!("  Tokens: {}", config.warmup.tokens);

    println!("\n{}", "Monitoring:".yellow());
    println!(
        "  Sample interval: {} ms",
        config.monitoring.sample_interval_ms
    );
    println!("  Thermal monitoring: {}", config.monitoring.enable_thermal);
    println!("  Power monitoring: {}", config.monitoring.enable_power);

    Ok(())
}
