#!/usr/bin/env python3
"""
Unified benchmark runner for multiple LLM engines.

Usage:
    python benchmark.py ollama-api gpt-oss:20b
    python benchmark.py ollama-cli llama3.2
    python benchmark.py mlx mlx-community/Qwen3-0.6B-4bit
    python benchmark.py llamacpp gpt-oss:20b  # defaults to localhost:8080
    python benchmark.py llamacpp gpt-oss:20b --port 9000  # custom port
    python benchmark.py mlx-distributed /path/to/model --hostfile ./m3-ultra-jaccl.json --backend jaccl
    python benchmark.py lmstudio local-model
    python benchmark.py exo local-model  # defaults to http://0.0.0.0:52415
"""

import argparse
import subprocess
import sys
from pathlib import Path

# Engines whose benchmark script can auto-detect the model from the server
# when no model is explicitly provided. For these, the dispatcher may invoke
# the script without a leading positional model argument.
AUTO_MODEL_ENGINES = {
    "lmstudio",
    "mtplx",
    "dflash-mlx",
    "mlx-vlm-server",
    "openai",
    "afms",
    "unsloth",
    "mlx-serve",
    "sglang",
    "lucebox",
    "rapid-mlx",
}


def get_available_engines():
    """Return list of available benchmark engines."""
    engines = {
        "ollama-api": {
            "script": "ollama_api_benchmark.py",
            "description": "Ollama Python API",
            "example": "gpt-oss:20b",
        },
        "ollama-cli": {
            "script": "ollama_cli_benchmark.py",
            "description": "Ollama CLI with verbose output",
            "example": "llama3.2",
        },
        "mlx": {
            "script": "mlx_benchmark.py",
            "description": "MLX framework (Apple Silicon only)",
            "example": "mlx-community/Qwen3-0.6B-4bit",
        },
        "mlx-distributed": {
            "script": "mlx_distributed_benchmark.py",
            "description": "MLX distributed generate via mlx.launch (e.g. JACCL)",
            "example": "/path/to/model --hostfile ./m3-ultra-jaccl.json --backend jaccl",
        },
        "llamacpp": {
            "script": "llamacpp_benchmark.py",
            "description": "llama.cpp server via HTTP API",
            "example": "gpt-oss:20b --port 9000",
        },
        "lmstudio": {
            "script": "lmstudio_benchmark.py",
            "description": "LM Studio local server",
            "example": "local-model",
        },
        "exo": {
            "script": "exo_benchmark.py",
            "description": "Exo OpenAI-compatible endpoint",
            "example": "local-model",
        },
        "openai": {
            "script": "openai_benchmark.py",
            "description": "Generic OpenAI-compatible endpoint (vLLM, llama.cpp, etc.)",
            "example": "local-model --base-url http://127.0.0.1:8000/v1",
        },
        "unsloth": {
            "script": "unsloth_benchmark.py",
            "description": "Unsloth Studio local server (OpenAI-compatible + server timings)",
            "example": "unsloth/Qwen3.6-35B-A3B-GGUF",
        },
        "vllm": {
            "script": "vllm_benchmark.py",
            "description": "vLLM server (streaming + /metrics + continuous batch)",
            "example": "Qwen/Qwen3-8B --base-url http://127.0.0.1:8000/v1",
        },
        "sglang": {
            "script": "sglang_benchmark.py",
            "description": "SGLang server (OpenAI-compatible + usage/cache/spec-decode stats)",
            "example": "Qwen/Qwen3-8B --base-url http://dgx1.local:8888/v1",
        },
        "lucebox": {
            "script": "lucebox_benchmark.py",
            "description": "Lucebox server (OpenAI-compatible + usage.timings prefill/decode stats)",
            "example": "qwen3.8-27b --base-url http://localhost:8081/v1",
        },
        "rapid-mlx": {
            "script": "rapidmlx_benchmark.py",
            "description": "Rapid-MLX server (Apple Silicon, OpenAI-compatible)",
            "example": "qwen3.5-4b-4bit --base-url http://localhost:8000/v1",
        },
        "afms": {
            "script": "apple_foundation_benchmark.py",
            "description": "Apple Foundation Models Serve local endpoint",
            "example": "system --base-url http://127.0.0.1:1976/v1 --contexts 0.5,1,2",
            "default_contexts": "0.5,1,2",
        },
        "mlx-vlm": {
            "script": "mlx_vlm_benchmark.py",
            "description": "MLX-VLM vision-language models (Apple Silicon)",
            "example": "mlx-community/Qwen2.5-VL-7B-Instruct-4bit",
        },
        "mlx-vlm-server": {
            "script": "mlx_vlm_server_benchmark.py",
            "description": "mlx-vlm HTTP server (Apple Silicon, OpenAI-compatible)",
            "example": "mlx-community/Qwen2.5-VL-7B-Instruct-4bit",
        },
        "omlx": {
            "script": "omlx_benchmark.py",
            "description": "oMLX inference server (Apple Silicon, OpenAI-compatible)",
            "example": "gemma-4-26b-a4b-it-4bit",
        },
        "mtplx": {
            "script": "mtplx_benchmark.py",
            "description": "MTPLX inference server (Apple Silicon, OpenAI-compatible)",
            "example": "mtplx-qwen36-27b-optimized-speed",
        },
        "dflash-mlx": {
            "script": "dflash_benchmark.py",
            "description": "dflash-mlx DFlash speculative decoding (Apple Silicon, OpenAI-compatible)",
            "example": "Qwen/Qwen3.6-27B",
        },
        "paroquant": {
            "script": "paroquant_benchmark.py",
            "description": "Paroquant quantized inference (MLX, Apple Silicon)",
            "example": "my-org/My-Model-PQ",
        },
        "vmlx": {
            "script": "vmlx_benchmark.py",
            "description": "vMLX / MLX Studio server (Apple Silicon, OpenAI-compatible)",
            "example": "mlx-community/Qwen3-8B-4bit",
        },
        "mlx-serve": {
            "script": "mlxserve_benchmark.py",
            "description": "mlx-serve server (Apple Silicon, OpenAI-compatible + server timings + batch)",
            "example": "Qwen3.6-27B-MTPLX-Optimized-Quality",
        },
    }
    return engines


def list_engines():
    """Print available engines and their descriptions."""
    engines = get_available_engines()
    print("\nAvailable benchmark engines:\n")
    print(f"{'Engine':<16} {'Status':<10} {'Description':<40} {'Example Model'}")
    print("-" * 90)

    for name, info in engines.items():
        status = info.get("status", "ready")
        status_symbol = "✓" if status == "ready" else "○"
        print(f"{name:<16} {status_symbol} {status:<8} {info['description']:<40} {info['example']}")

    print("\nUsage: python benchmark.py <engine> <model> [options]")
    print("\nExamples:")
    for name, info in engines.items():
        if info.get("status", "ready") == "ready":
            print(f"  python benchmark.py {name} {info['example']}")


def run_benchmark(engine, model, args):
    """Run the appropriate benchmark script based on engine selection."""
    engines = get_available_engines()

    if engine not in engines:
        print(f"Error: Unknown engine '{engine}'")
        list_engines()
        return 1

    engine_info = engines[engine]

    # Check if engine is implemented
    if engine_info.get("status") == "planned":
        print(f"Error: Engine '{engine}' is planned but not yet implemented.")
        print(
            f"Currently available engines: {', '.join([e for e, info in engines.items() if info.get('status', 'ready') == 'ready'])}"
        )
        return 1

    # Check if script exists
    script_path = Path(__file__).parent / engine_info["script"]
    if not script_path.exists():
        print(f"Error: Benchmark script '{engine_info['script']}' not found.")
        return 1

    # Build command. Only pass `model` as the leading positional if we have
    # a real model name — auto-detect engines (e.g. lmstudio) can resolve
    # it from the server themselves.
    cmd = [sys.executable, str(script_path)]
    if model:
        cmd.append(model)
    cmd.extend(args)

    print(f"Running {engine} benchmark for model: {model or '(auto-detect)'}")
    print(f"Command: {' '.join(cmd)}\n")

    # Run the benchmark
    try:
        result = subprocess.run(cmd)
        return result.returncode
    except KeyboardInterrupt:
        print("\nBenchmark interrupted by user.")
        return 130
    except Exception as e:
        print(f"Error running benchmark: {e}")
        return 1


def main():
    engines = get_available_engines()
    available_engines = [name for name, info in engines.items() if info.get("status", "ready") == "ready"]

    parser = argparse.ArgumentParser(
        description="Unified LLM benchmark runner for multiple engines",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python benchmark.py ollama-api gpt-oss:20b
  python benchmark.py ollama-cli llama3.2 --contexts 2,4,8
  python benchmark.py mlx mlx-community/Qwen3-0.6B-4bit --kv-bit 4
  python benchmark.py mlx-distributed /path/to/model --hostfile ./m3-ultra-jaccl.json --backend jaccl
  python benchmark.py exo local-model --base-url http://0.0.0.0:52415
  
  # List available engines
  python benchmark.py --list-engines
        """,
    )

    # Special argument to list engines
    parser.add_argument(
        "--list-engines",
        action="store_true",
        help="List available benchmark engines and exit",
    )

    # Positional arguments
    parser.add_argument(
        "engine",
        nargs="?",
        choices=available_engines,
        help=f"Benchmark engine to use: {', '.join(available_engines)}",
    )

    parser.add_argument(
        "model",
        nargs="?",
        help="Model identifier or path (format depends on engine)",
    )

    # Common options that will be passed through
    parser.add_argument(
        "--contexts",
        default=None,
        help="Comma-separated list of context sizes to benchmark (default: 0.5,1,2,4,8,16,32)",
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=128,
        help="Maximum tokens to generate (default: 128)",
    )

    parser.add_argument(
        "--save-responses",
        action="store_true",
        help="Save model responses to files",
    )

    parser.add_argument(
        "--output-csv",
        default="benchmark_results.csv",
        help="Output CSV filename (default: benchmark_results.csv)",
    )

    parser.add_argument(
        "--output-chart",
        default="benchmark_chart.png",
        help="Output chart filename (default: benchmark_chart.png)",
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=3600,
        help="Timeout in seconds for each benchmark (default: 3600 = 60 minutes)",
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=2,
        help="Number of runs per context size; peak decode and prefill are kept independently (default: 2)",
    )

    # Engine-specific options
    parser.add_argument(
        "--kv-bit",
        type=float,
        help="KV cache bit size for MLX engines (e.g., 4, 8, or 3.5 for TurboQuant)",
    )
    parser.add_argument(
        "--kv-quant-scheme",
        default=None,
        help="(MLX-VLM) KV quantization scheme: uniform or turboquant",
    )
    parser.add_argument(
        "--max-kv-size",
        type=int,
        help="KV cache size in tokens for MLX engines",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="(MLX) Allow running custom model/tokenizer code when loading",
    )

    parser.add_argument(
        "--host",
        default="localhost",
        help="Host for server engines (llama.cpp, mlx-distributed) (default: localhost)",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port for llama.cpp server (default: 8080)",
    )

    parser.add_argument(
        "--base-url",
        help="Base URL for OpenAI-compatible engines (e.g., http://127.0.0.1:8000/v1)",
    )
    parser.add_argument(
        "--api-key",
        help="API key for OpenAI-compatible engines (default: $OPENAI_API_KEY or 'no-key')",
    )

    parser.add_argument(
        "--backend",
        default="jaccl",
        help="Backend for mlx-distributed launch (default: jaccl)",
    )
    parser.add_argument(
        "--hostfile",
        help="Hostfile JSON path for mlx-distributed launch",
    )
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        help="Environment variable for mlx-distributed launch, KEY=VALUE (repeatable)",
    )
    parser.add_argument(
        "--launcher",
        default="mlx.launch",
        help="Launcher command for mlx-distributed (default: mlx.launch)",
    )
    parser.add_argument(
        "--sharded-script",
        default="mlx_lm/examples/sharded_generate.py",
        help="Path to sharded_generate.py for mlx-distributed",
    )
    parser.add_argument(
        "--pipeline",
        action="store_true",
        help="Use pipeline parallelism for mlx-distributed",
    )

    # Parse arguments
    args, unknown_args = parser.parse_known_args()

    # Handle --list-engines
    if args.list_engines:
        list_engines()
        return 0

    # Check required arguments
    if not args.engine:
        parser.print_help()
        print("\nError: Engine is required.")
        list_engines()
        return 1

    # Defensive: argparse's `parse_known_args` combined with nargs='?' for the
    # `model` positional can accidentally slurp a stray token into args.model
    # when there's an unknown flag (e.g. a typo like --bstch-sizes). Reject
    # values that clearly aren't a model name — anything starting with '-',
    # or anything that looks like a comma-separated number list. If the user
    # omitted the model entirely, rescue the stray token by pushing it back
    # into unknown_args so the downstream script still sees it.
    def _looks_like_garbage_model(value: str) -> bool:
        if not value:
            return False
        if value.startswith("-"):
            return True
        stripped = value.replace(",", "").replace(".", "")
        return stripped.isdigit()

    if args.model and _looks_like_garbage_model(args.model):
        print(
            f"Warning: '{args.model}' doesn't look like a model name — "
            f"treating it as a stray argument. (Likely caused by a typo in "
            f"a flag name upstream of it.)"
        )
        unknown_args.insert(0, args.model)
        args.model = None

    if not args.model and args.engine not in AUTO_MODEL_ENGINES:
        parser.print_help()
        print(f"\nError: Model is required for engine '{args.engine}'.")
        engine_info = engines.get(args.engine, {})
        if engine_info.get("example"):
            print(f"Example: python benchmark.py {args.engine} {engine_info['example']}")
        return 1

    # Build arguments to pass to the specific benchmark script
    pass_through_args = []

    # Add common arguments
    contexts = args.contexts or engines[args.engine].get("default_contexts", "0.5,1,2,4,8,16,32")
    pass_through_args.extend(["--contexts", contexts])
    pass_through_args.extend(["--max-tokens", str(args.max_tokens)])
    pass_through_args.extend(["--timeout", str(args.timeout)])
    pass_through_args.extend(["--runs", str(args.runs)])

    if args.save_responses:
        pass_through_args.append("--save-responses")

    pass_through_args.extend(["--output-csv", args.output_csv])
    pass_through_args.extend(["--output-chart", args.output_chart])

    # Add engine-specific arguments
    if args.engine == "mlx" and args.kv_bit is not None:
        pass_through_args.extend(["--kv-bit", str(args.kv_bit)])
    if args.engine == "mlx-vlm" and args.kv_bit is not None:
        pass_through_args.extend(["--kv-bits", str(args.kv_bit)])
    if args.engine == "mlx-vlm" and args.kv_quant_scheme is not None:
        pass_through_args.extend(["--kv-quant-scheme", args.kv_quant_scheme])
    if args.engine in ("mlx", "mlx-vlm") and args.max_kv_size is not None:
        pass_through_args.extend(["--max-kv-size", str(args.max_kv_size)])
    if args.engine in ("mlx", "mlx-vlm") and args.trust_remote_code:
        pass_through_args.append("--trust-remote-code")

    if args.engine == "llamacpp":
        pass_through_args.extend(["--host", args.host])
        pass_through_args.extend(["--port", str(args.port)])
    if args.engine in ("openai", "afms", "vllm", "unsloth", "sglang", "lucebox", "rapid-mlx"):
        if args.base_url:
            pass_through_args.extend(["--base-url", args.base_url])
        if args.api_key:
            pass_through_args.extend(["--api-key", args.api_key])
    if args.engine == "mlx-distributed":
        if not args.hostfile:
            print("Error: --hostfile is required for engine 'mlx-distributed'.")
            print("Example: python benchmark.py mlx-distributed /path/to/model --hostfile ./m3-ultra-jaccl.json")
            return 1
        pass_through_args.extend(["--backend", args.backend])
        pass_through_args.extend(["--hostfile", args.hostfile])
        pass_through_args.extend(["--launcher", args.launcher])
        pass_through_args.extend(["--sharded-script", args.sharded_script])
        if args.pipeline:
            pass_through_args.append("--pipeline")
        for env_var in args.env:
            pass_through_args.extend(["--env", env_var])

    # Add any unknown arguments (for future compatibility)
    pass_through_args.extend(unknown_args)

    # Run the benchmark
    return run_benchmark(args.engine, args.model, pass_through_args)


if __name__ == "__main__":
    sys.exit(main())
