# Hourglass

Inspired by [modal-labs/stopwatch](https://github.com/modal-labs/stopwatch)  
Written for [Distributed Hate Machine/Reviving Jetson Nano to run some LLMs](https://distributedhatemachine.github.io/posts/jetson/)

A Rust-based CLI tool for benchmarking Large Language Models (LLMs) on edge devices and personal computers. Unlike cloud-focused benchmarks, Hourglass is designed for resource-constrained devices with thermal throttling, limited memory, and shared CPU/GPU memory architectures.

## Features

- **Comprehensive Metrics**: Measures inference performance, system resource usage, and derives real-world usability metrics
- **Multi-Backend Support**: CPU, CUDA (Jetson/x86), Metal (Apple Silicon), and Vulkan
- **Edge Device Focus**: Optimized for devices like Jetson Nano, Raspberry Pi, and laptops
- **System Monitoring**: Tracks CPU/GPU usage, memory, temperature, and power consumption during inference
- **Flexible Configuration**: YAML-based configuration for easy customization
- **Structured Output**: JSON output for easy analysis and visualization

## Supported Platforms

1. **Jetson Nano 2GB** - Linux ARM64 with CUDA
2. **x86_64 Linux** - With optional CUDA/ROCm
3. **Apple Silicon macOS** - Metal backend
4. **ARM Linux** - Raspberry Pi, CPU-only

## Installation

### Prerequisites

- Rust 1.80+ (edition 2024)
- CMake (required for building llama.cpp)
- For CUDA: NVIDIA drivers and CUDA toolkit (10.2+)
- For Metal: macOS with Apple Silicon

### Build from Source

```bash
git clone https://github.com/yourusername/hourglass.git
cd hourglass

# Build with default features (CPU + llama.cpp)
cargo build --release

# Build with CUDA support
cargo build --release --features cuda
```

The binary will be available at `target/release/hourglass`.

**Note**: The first build may take several minutes as it compiles llama.cpp from source.

### Installation via Cargo

```bash
# Install from local source
cargo install --path .

# Or install with specific features
cargo install --path . --features cuda
```

## Quick Start

### 1. Prepare a Model

Download a GGUF model (e.g., from Hugging Face):

```bash
mkdir -p models
# Example: Download a small Qwen2 model
wget https://huggingface.co/Qwen/Qwen2-0.5B-Instruct-GGUF/resolve/main/qwen2-0_5b-instruct-q4_k_m.gguf \
  -O models/qwen2-0.5b-instruct-q4_k_m.gguf
```

### 2. Detect Hardware

```bash
hourglass hardware
```

This will display your system's CPU, memory, GPU, and recommended backend.

### 3. Run a Benchmark

```bash
# Use a pre-configured example
hourglass bench --config configs/jetson-nano.yaml --output results.json

# Or create your own configuration
hourglass bench --config my-config.yaml --output my-results.json
```

### 4. Validate Configuration

Before running a benchmark, validate your config:

```bash
hourglass validate --config configs/jetson-nano.yaml
```

## Configuration

Hourglass uses YAML files for configuration. Here's a minimal example:

```yaml
model:
  path: "./models/qwen2-0.5b-instruct-q4_k_m.gguf"
  name: "Qwen2 0.5B Q4_K_M"
  architecture:
    dense:
      params_b: 0.5
  quantization: Q4_K_M
  context_length: 8192

scenarios:
  - name: "chat_short"
    prompt_tokens: 128
    generate_tokens: 256
    use_case: chat

hardware:
  backend:
    type: cuda
    device_id: 0
  cpu_threads: 4
  gpu_layers: 24

warmup:
  enabled: true
  iterations: 3
  tokens: 128

monitoring:
  sample_interval_ms: 100
  enable_thermal: true
  enable_power: true
```

### Configuration Options

#### Model

- `path`: Path to GGUF model file
- `name`: Optional display name
- `architecture`: Model architecture (dense or moe)
- `quantization`: Quantization level (F16, Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q4_0, Q3_K_M, Q2_K)
- `context_length`: Maximum context length

#### Scenarios

- `name`: Scenario identifier
- `prompt_tokens`: Number of tokens in prompt
- `generate_tokens`: Number of tokens to generate
- `use_case`: Type of workload (chat, completion, rag, long_context, batch)
- `batch_size`: Batch size for processing (default: 512)

#### Hardware

- `backend`: Backend type (cpu, cuda, metal, vulkan)
- `cpu_threads`: Number of CPU threads to use
- `gpu_layers`: Number of layers to offload to GPU

#### Warmup

- `enabled`: Whether to run warmup iterations
- `iterations`: Number of warmup runs (default: 3)
- `tokens`: Tokens to generate during warmup (default: 128)

#### Monitoring

- `sample_interval_ms`: Sampling interval for system metrics (default: 100ms)
- `enable_thermal`: Monitor temperature
- `enable_power`: Monitor power consumption

## Example Configurations

The `configs/` directory includes examples for different platforms:

- `jetson-nano.yaml`: Jetson Nano 2GB with CUDA
- `macbook-m3.yaml`: Apple Silicon with Metal
- `linux-cpu.yaml`: Generic Linux CPU-only

## Output

Hourglass generates JSON output with the following structure:

```json
{
  "metadata": {
    "hourglass_version": "0.1.0",
    "timestamp": "2025-12-05T10:30:00Z",
    "hardware": { ... },
    "model": { ... }
  },
  "results": [
    {
      "scenario": "chat_short",
      "inference": {
        "ttft_ms": 1250.5,
        "itl_mean_ms": 150.2,
        "eval_tps": 6.7,
        ...
      },
      "system": {
        "ram_peak_mb": 1650.5,
        "cpu_peak_percent": 95.3,
        ...
      },
      "usability": {
        "acceptable_for_chat": true,
        "thermal_stable": true,
        ...
      }
    }
  ]
}
```

### Metrics Explained

#### Inference Metrics

- **TTFT** (Time to First Token): Latency until first token is generated
- **ITL** (Inter-Token Latency): Time between consecutive tokens
- **TTLT** (Time to Last Token): Total inference time
- **Prompt Eval TPS**: Tokens per second during prompt processing (prefill)
- **Eval TPS**: Tokens per second during generation (decode)

#### System Metrics

- **RAM/VRAM**: Peak and mean memory usage
- **CPU/GPU**: Peak and mean utilization percentage
- **Temperature**: Max and mean temperatures
- **Power**: Mean power consumption and total energy
- **Events**: Throttle and memory pressure events detected

#### Usability Metrics

- **Acceptable for Chat**: eval_tps >= 2.0 tokens/s
- **Acceptable for Completion**: eval_tps >= 5.0 tokens/s
- **Acceptable for Batch**: eval_tps >= 20.0 tokens/s
- **Performance Variance**: Coefficient of variation of ITL
- **Thermal Stable**: No throttling events detected
- **Memory Stable**: No memory pressure events

## CLI Commands

### Benchmark

Run benchmarks with a configuration file:

```bash
hourglass bench --config <CONFIG_PATH> [OPTIONS]
```

Options:
- `--config, -c`: Path to YAML configuration file (required)
- `--output, -o`: Output file path for JSON results (optional)
- `--gpu-layers`: Override GPU layers setting from config
- `--verbose, -v`: Enable verbose logging

### Hardware Detection

Display detected hardware information:

```bash
hourglass hardware
```

### Configuration Validation

Validate a configuration file:

```bash
hourglass validate --config <CONFIG_PATH>
```

## Development

### Running Tests

```bash
cargo test
```

### Building with Specific Features

```bash
# Default: CPU with llama.cpp
cargo build --release

# With CUDA support
cargo build --release --features cuda
```

### LLM Inference Engine

Hourglass uses [llama-cpp-2](https://crates.io/crates/llama-cpp-2) for LLM inference, which provides Rust bindings to the [llama.cpp](https://github.com/ggerganov/llama.cpp) library.

The `llama-cpp` feature is enabled by default and required for benchmarking.

## Architecture

```
hourglass/
├── src/
│   ├── main.rs          # CLI entry point
│   ├── lib.rs           # Library exports
│   ├── error.rs         # Error types
│   ├── config.rs        # Configuration parsing
│   ├── hardware.rs      # Hardware detection
│   ├── runner.rs        # LLM inference runner
│   ├── monitor.rs       # System metrics monitoring
│   ├── metrics.rs       # Metric types and analysis
│   └── output.rs        # JSON output generation
├── configs/             # Example configurations
└── Cargo.toml
```

## License

MIT License - See LICENSE file for details
