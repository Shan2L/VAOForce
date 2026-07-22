BENCH_SERVE_DEFAULT_CONFIG = {
    "serve_cfg": {
        "--host": "0.0.0.0",
        "--trust-remote-code": None,
        "--no-enable-chunked-prefill": None,
        "--no-enable-prefix-caching": None,
        "--gpu-memory-utilization": 0.9,
        "--max-model-len": 32768,
        "-tp": 2,
    },
    "bench_cfg": {
        "--backend": "vllm",
        "--host": "0.0.0.0",
        "--endpoint": "/v1/completions",
        "--ignore-eos": None,
        "--dataset-name": "random",
        "--random-input-len": 2048,
        "--random-output-len": 128,
        "--max-concurrency": 32,
        "--num-prompts": 64,
        "--request-rate": "inf",
    },
}


VLLM_THROUGHPUT_DEFAULT_CONFIG = {
    "--input-len": 2048,
    "--output-len": 128,
    "--num-prompts": 64,
    "--trust-remote-code": None,
    "--tensor-parallel-size": 2,
}


VLLM_LATENCY_DEFAULT_CONFIG = {
    "--input-len": 2048,
    "--output-len": 128,
    "--batch-size": 1,
    "--trust-remote-code": None,
    "--tensor-parallel-size": 2,
}
