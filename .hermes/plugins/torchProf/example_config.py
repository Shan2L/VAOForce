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

PROFILER_DEFAULT_CONFIG = {
    "profiler": "torch",
    "torch_profiler_dir": "/app/VAOForce/workdir/vllm-profile",
    "capture_torch_profiler_dir": "/app/VAOForce/workdir/vllm-profile/capture_traces",
    "detailed_trace_annotation": True,
    "torch_profiler_record_shapes": True,
    "torch_profiler_with_stack": False,
    "torch_profiler_with_memory": True,
    "torch_profiler_with_flops": False,
    "torch_profiler_use_gzip": True,
    "delay_iterations": 20,
    "max_iterations": 50,
}
