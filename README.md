# Tiny-LLM Enhanced

Enhanced version of [skyzh/tiny-llm](https://github.com/skyzh/tiny-llm) with architecture analysis, serving strategy simulation, and performance benchmarking toolkit.

The original project is a hands-on course on LLM serving using MLX for Apple Silicon, building Qwen2/Qwen3 inference from scratch — attention, RoPE, KV cache, flash attention, continuous batching, speculative decoding.

## Enhancement Modules

### 1. Architecture Analysis (`tiny_llm_enhanced.analysis`)

Model architecture profiling and serving cost estimation.

- **ModelConfig**: Dataclass with presets for Qwen2 (0.5B/1.5B/7B) and Qwen3 (0.6B/1.7B/4B), parameter counting, memory estimation
- **AttentionAnalyzer**: FLOPs per token, KV cache sizing, GQA efficiency ratio, memory budget recommendations
- **LayerAnalyzer**: Per-component breakdown (QKV proj, MLP, norms), bottleneck identification, quantization savings
- **ServingAnalyzer**: Prefill/decode cost modeling, speculative decoding analysis, batch throughput, continuous batching comparison
- **ArchitectureComparator**: Multi-model comparison with efficiency scoring and hardware recommendations

```python
from tiny_llm_enhanced import ModelConfig, ArchitectureComparator

configs = [ModelConfig.qwen2_0_5b(), ModelConfig.qwen2_7b(), ModelConfig.qwen3_4b()]
comparator = ArchitectureComparator()
print(comparator.format_report(configs))
# ASCII table with params, memory, GQA efficiency, FLOPs, efficiency scores
```

### 2. Serving Strategy (`tiny_llm_enhanced.serving`)

Request scheduling simulation and KV cache management analysis.

- **SchedulerSimulator**: Four scheduling strategies — FCFS, SJF, priority-based, continuous batching — with latency/throughput comparison
- **KVCacheManager**: Memory-per-slot calculation, slot utilization tracking, eviction strategies (LRU/FIFO/shortest), optimal slot sizing
- **ChunkedPrefillAnalyzer**: Chunk size impact analysis, optimal chunk selection for decode latency targets, pipeline efficiency
- **SpeculativeDecodingAnalyzer**: Acceptance rate impact, optimal draft count, draft model requirements, cost-benefit analysis

```python
from tiny_llm_enhanced import RequestProfile, SchedulerSimulator

requests = [
    RequestProfile("r1", prompt_length=512, max_output_length=128),
    RequestProfile("r2", prompt_length=64, max_output_length=256),
    RequestProfile("r3", prompt_length=256, max_output_length=64),
]
scheduler = SchedulerSimulator(batch_size=4)
comparison = scheduler.compare_schedules(requests)
# Compares avg_latency, p99_latency, throughput across strategies
```

### 3. Performance Benchmarking (`tiny_llm_enhanced.benchmark`)

Hardware profiling and deployment planning.

- **HardwareProfile**: 16 presets — Apple Silicon (M1/M2/M3/M4 + Pro/Max/Ultra), NVIDIA (A100 40/80GB, H100)
- **PerformanceEstimator**: Tokens/second for prefill and decode, TTFT, ITL, roofline analysis (compute vs memory bound)
- **MemoryPlanner**: Model + KV cache + activation memory, max batch size/context length for memory budget, quantization impact
- **ThroughputBenchmark**: Batch size and sequence length sweeps, optimal batch sizing, cross-hardware comparison with ASCII reports
- **DeploymentPlanner**: Deployment feasibility analysis, QPS scaling, cost estimation, hardware recommendations

```python
from tiny_llm_enhanced import HardwareProfile, DeploymentPlanner

planner = DeploymentPlanner(
    model_params=494_000_000, num_layers=24,
    hidden_size=896, num_kv_heads=2, head_dim=64
)
plan = planner.plan_deployment(
    HardwareProfile.m1_pro(), target_qps=2.0,
    avg_prompt_len=128, avg_output_len=32
)
print(planner.format_deployment_plan(plan))
```

## Installation

```bash
git clone https://github.com/Rlin1027/tiny-llm-enhanced.git
cd tiny-llm-enhanced
pip install -e .  # Original project setup
```

The enhanced modules (`tiny_llm_enhanced/`) have zero additional dependencies — pure Python only.

## Testing

```bash
python3 -m pytest tests/test_analysis.py tests/test_serving.py tests/test_benchmark.py -v
```

117 tests covering all three modules (38 + 37 + 42).

## Project Structure

```
tiny-llm-enhanced/
├── tiny_llm_enhanced/          # Enhancement package (zero deps)
│   ├── __init__.py             # Public API exports
│   ├── analysis.py             # Architecture analysis & profiling
│   ├── serving.py              # Serving strategy & scheduling
│   └── benchmark.py            # Performance benchmarking & planning
├── tests/
│   ├── test_analysis.py        # 38 tests
│   ├── test_serving.py         # 37 tests
│   └── test_benchmark.py       # 42 tests
├── src/tiny_llm_ref/           # Original reference implementation (untouched)
│   ├── attention.py            # SDPA, GQA, Flash Attention
│   ├── kv_cache.py             # KV cache implementations
│   ├── generate.py             # Text generation + speculative decoding
│   ├── batch.py                # Continuous batching
│   ├── qwen2_week1.py          # Qwen2 model (basic)
│   ├── qwen2_week2.py          # Qwen2 model (with KV cache)
│   └── qwen3.py                # Qwen3 model
└── book/                       # Course material
```

## License

Apache 2.0 (same as original)

## Credits

- Original: [skyzh/tiny-llm](https://github.com/skyzh/tiny-llm) (3.8k stars) — LLM Serving in a Week
- Enhanced by: [Rlin1027](https://github.com/Rlin1027)
