#!/usr/bin/env python3
"""Benchmark a Rapid-MLX server.

Rapid-MLX (https://github.com/raullenchai/Rapid-MLX) serves MLX models on Apple
Silicon behind the OpenAI chat API, so this is just the generic engine with
Rapid-MLX's tag, label, and default port.
"""

import sys

import openai_benchmark


def main() -> int:
    return openai_benchmark.main(tag="rapid_mlx", name="Rapid-MLX", default_base_url="http://localhost:8000/v1")


if __name__ == "__main__":
    sys.exit(main())
