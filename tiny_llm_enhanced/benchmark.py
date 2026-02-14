"""Performance Benchmarking & Hardware Planning Module

Pure-Python benchmarking analysis for LLM inference without requiring MLX.
Provides hardware profiling, performance estimation, memory planning, and deployment analysis.
"""

from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
import math


@dataclass
class HardwareProfile:
    """Hardware specifications for performance estimation."""

    name: str
    memory_gb: float
    compute_tflops: float
    memory_bandwidth_gb_s: float
    chip_type: str  # 'cpu' | 'gpu' | 'apple_silicon'

    def __post_init__(self):
        if self.chip_type not in ('cpu', 'gpu', 'apple_silicon'):
            raise ValueError(f"Invalid chip_type: {self.chip_type}")

    def arithmetic_intensity_threshold(self) -> float:
        """Return ops/byte threshold for compute vs memory bound.

        Above this threshold, operations are compute-bound.
        Below it, they are memory-bandwidth-bound.
        """
        # ops/byte = FLOPS / bandwidth
        # Convert: TFLOPS = 10^12 FLOPS, GB/s = 10^9 bytes/s
        return self.compute_tflops * 1e12 / (self.memory_bandwidth_gb_s * 1e9)

    @classmethod
    def m1(cls):
        return cls("M1", 16, 2.6, 68.25, "apple_silicon")

    @classmethod
    def m1_pro(cls):
        return cls("M1 Pro", 32, 5.2, 200, "apple_silicon")

    @classmethod
    def m1_max(cls):
        return cls("M1 Max", 64, 10.4, 400, "apple_silicon")

    @classmethod
    def m1_ultra(cls):
        return cls("M1 Ultra", 128, 20.8, 800, "apple_silicon")

    @classmethod
    def m2(cls):
        return cls("M2", 24, 3.6, 100, "apple_silicon")

    @classmethod
    def m2_pro(cls):
        return cls("M2 Pro", 32, 5.68, 200, "apple_silicon")

    @classmethod
    def m2_max(cls):
        return cls("M2 Max", 96, 13.6, 400, "apple_silicon")

    @classmethod
    def m3(cls):
        return cls("M3", 24, 4.1, 100, "apple_silicon")

    @classmethod
    def m3_pro(cls):
        return cls("M3 Pro", 36, 6.2, 150, "apple_silicon")

    @classmethod
    def m3_max(cls):
        return cls("M3 Max", 128, 14.2, 300, "apple_silicon")

    @classmethod
    def m4(cls):
        return cls("M4", 32, 4.5, 120, "apple_silicon")

    @classmethod
    def m4_pro(cls):
        return cls("M4 Pro", 48, 7.1, 273, "apple_silicon")

    @classmethod
    def m4_max(cls):
        return cls("M4 Max", 128, 16.3, 546, "apple_silicon")

    @classmethod
    def a100_40gb(cls):
        return cls("A100 40GB", 40, 312, 1555, "gpu")

    @classmethod
    def a100_80gb(cls):
        return cls("A100 80GB", 80, 312, 2039, "gpu")

    @classmethod
    def h100(cls):
        return cls("H100", 80, 989, 3350, "gpu")


class PerformanceEstimator:
    """Estimate performance metrics for LLM inference."""

    def __init__(self, model_params: int, hardware: HardwareProfile):
        self.model_params = model_params
        self.hardware = hardware

    def _flops_per_token(self, batch_size: int, seq_len: int, phase: str) -> float:
        """Calculate FLOPs per token for prefill or decode.

        Prefill: 2 * batch_size * seq_len * model_params (full attention)
        Decode: 2 * batch_size * model_params (autoregressive)
        """
        if phase == "prefill":
            # Forward pass: ~2 * params FLOPs per token
            # Attention scales with seq_len
            return 2 * self.model_params * seq_len
        else:  # decode
            return 2 * self.model_params

    def _arithmetic_intensity(self, batch_size: int, seq_len: int, phase: str) -> float:
        """Calculate arithmetic intensity (ops/byte).

        This determines if we're compute-bound or memory-bound.
        """
        flops_per_token = self._flops_per_token(batch_size, seq_len, phase)
        # Bytes accessed: model weights (2 bytes/param for fp16)
        # KV cache access is relatively small for large models
        bytes_per_token = self.model_params * 2
        return flops_per_token / bytes_per_token

    def is_compute_bound(self, batch_size: int, seq_len: int, phase: str = "decode") -> bool:
        """Check if operation is compute-bound vs memory-bound."""
        intensity = self._arithmetic_intensity(batch_size, seq_len, phase)
        threshold = self.hardware.arithmetic_intensity_threshold()
        return intensity > threshold

    def tokens_per_second_prefill(self, batch_size: int, seq_len: int) -> float:
        """Estimate tokens/second during prefill phase."""
        flops_per_token = self._flops_per_token(batch_size, seq_len, "prefill")
        intensity = self._arithmetic_intensity(batch_size, seq_len, "prefill")
        threshold = self.hardware.arithmetic_intensity_threshold()

        if intensity > threshold:
            # Compute-bound
            total_flops = batch_size * flops_per_token
            achievable_tflops = self.hardware.compute_tflops * 0.7  # 70% efficiency
            tokens_per_sec = (achievable_tflops * 1e12) / flops_per_token
        else:
            # Memory-bound
            bytes_per_token = self.model_params * 2
            achievable_bandwidth = self.hardware.memory_bandwidth_gb_s * 0.8  # 80% efficiency
            tokens_per_sec = (achievable_bandwidth * 1e9) / bytes_per_token

        return tokens_per_sec * batch_size

    def tokens_per_second_decode(self, batch_size: int, seq_len: int) -> float:
        """Estimate tokens/second during decode phase (typically memory-bound)."""
        flops_per_token = self._flops_per_token(batch_size, seq_len, "decode")
        bytes_per_token = self.model_params * 2

        # Decode is usually memory-bound due to low arithmetic intensity
        achievable_bandwidth = self.hardware.memory_bandwidth_gb_s * 0.8
        tokens_per_sec = (achievable_bandwidth * 1e9) / bytes_per_token

        return tokens_per_sec * batch_size

    def time_to_first_token(self, prompt_length: int) -> float:
        """Estimate TTFT (time to first token) in milliseconds."""
        tok_per_sec = self.tokens_per_second_prefill(1, prompt_length)
        return (prompt_length / tok_per_sec) * 1000

    def inter_token_latency(self) -> float:
        """Estimate ITL (inter-token latency) in milliseconds for single request."""
        tok_per_sec = self.tokens_per_second_decode(1, 1)
        return (1 / tok_per_sec) * 1000

    def roofline_analysis(self, batch_size: int, seq_len: int, phase: str = "decode") -> Dict:
        """Perform roofline analysis to identify bottleneck."""
        intensity = self._arithmetic_intensity(batch_size, seq_len, phase)
        threshold = self.hardware.arithmetic_intensity_threshold()

        if intensity > threshold:
            bottleneck = "compute"
            peak_achievable = self.hardware.compute_tflops * 0.7
        else:
            bottleneck = "memory"
            # Peak TFLOPS limited by bandwidth
            peak_achievable = (self.hardware.memory_bandwidth_gb_s * 1e9 * intensity) / 1e12 * 0.8

        return {
            "arithmetic_intensity": intensity,
            "peak_achievable_tflops": peak_achievable,
            "bottleneck": bottleneck
        }


class MemoryPlanner:
    """Plan memory requirements for LLM inference."""

    def __init__(self, model_params: int, num_layers: int, hidden_size: int,
                 num_kv_heads: int, head_dim: int):
        self.model_params = model_params
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim

    def model_memory(self, dtype_bytes: int = 2) -> int:
        """Calculate memory for model weights in bytes."""
        return self.model_params * dtype_bytes

    def kv_cache_memory(self, seq_len: int, batch_size: int = 1, dtype_bytes: int = 2) -> int:
        """Calculate memory for KV cache in bytes.

        KV cache stores: 2 (K+V) * num_layers * batch_size * seq_len * num_kv_heads * head_dim
        """
        kv_size = 2 * self.num_layers * batch_size * seq_len * self.num_kv_heads * self.head_dim
        return kv_size * dtype_bytes

    def activation_memory(self, batch_size: int, seq_len: int) -> int:
        """Estimate activation memory in bytes.

        Rough estimate: ~4x hidden_size per token per layer for intermediate activations.
        """
        # Activations for attention (Q, K, V, output) + FFN (2x expansion typical)
        activations_per_token = self.hidden_size * 8  # Conservative estimate
        total_activations = batch_size * seq_len * activations_per_token * self.num_layers
        return total_activations * 2  # fp16

    def total_memory(self, batch_size: int, seq_len: int, dtype_bytes: int = 2) -> int:
        """Calculate total memory requirement in bytes."""
        model = self.model_memory(dtype_bytes)
        kv = self.kv_cache_memory(seq_len, batch_size, dtype_bytes)
        activations = self.activation_memory(batch_size, seq_len)
        return model + kv + activations

    def max_batch_size(self, memory_budget_gb: float, seq_len: int, dtype_bytes: int = 2) -> int:
        """Calculate maximum batch size that fits in memory budget."""
        memory_budget_bytes = memory_budget_gb * 1e9
        model_mem = self.model_memory(dtype_bytes)
        available = memory_budget_bytes - model_mem

        if available <= 0:
            return 0

        # Binary search for max batch size
        low, high = 1, 10000
        max_batch = 0

        while low <= high:
            mid = (low + high) // 2
            kv = self.kv_cache_memory(seq_len, mid, dtype_bytes)
            act = self.activation_memory(mid, seq_len)

            if kv + act <= available:
                max_batch = mid
                low = mid + 1
            else:
                high = mid - 1

        return max_batch

    def max_context_length(self, memory_budget_gb: float, batch_size: int = 1,
                          dtype_bytes: int = 2) -> int:
        """Calculate maximum context length that fits in memory budget."""
        memory_budget_bytes = memory_budget_gb * 1e9
        model_mem = self.model_memory(dtype_bytes)
        available = memory_budget_bytes - model_mem

        if available <= 0:
            return 0

        # Binary search for max sequence length
        low, high = 1, 1000000
        max_len = 0

        while low <= high:
            mid = (low + high) // 2
            kv = self.kv_cache_memory(mid, batch_size, dtype_bytes)
            act = self.activation_memory(batch_size, mid)

            if kv + act <= available:
                max_len = mid
                low = mid + 1
            else:
                high = mid - 1

        return max_len

    def quantization_memory(self, bits: int = 4) -> int:
        """Calculate model memory with quantization in bytes."""
        return self.model_params * bits // 8


class ThroughputBenchmark:
    """Benchmark throughput across configurations."""

    def __init__(self, hardware: HardwareProfile, model_params: int):
        self.hardware = hardware
        self.model_params = model_params
        self.estimator = PerformanceEstimator(model_params, hardware)

    def sweep_batch_sizes(self, seq_len: int, batch_sizes: Optional[List[int]] = None) -> List[Dict]:
        """Sweep across batch sizes and return performance metrics."""
        if batch_sizes is None:
            batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128]

        results = []
        for bs in batch_sizes:
            tok_s = self.estimator.tokens_per_second_decode(bs, seq_len)
            latency_ms = (bs / tok_s) * 1000 if tok_s > 0 else float('inf')
            # Rough memory estimate (model + KV cache)
            memory_gb = (self.model_params * 2 + bs * seq_len * 1024) / 1e9

            results.append({
                "batch_size": bs,
                "tok_s": round(tok_s, 2),
                "latency_ms": round(latency_ms, 2),
                "memory_gb": round(memory_gb, 2)
            })

        return results

    def sweep_seq_lengths(self, batch_size: int, seq_lengths: Optional[List[int]] = None) -> List[Dict]:
        """Sweep across sequence lengths and return performance metrics."""
        if seq_lengths is None:
            seq_lengths = [128, 256, 512, 1024, 2048, 4096, 8192]

        results = []
        for seq_len in seq_lengths:
            tok_s = self.estimator.tokens_per_second_decode(batch_size, seq_len)
            latency_ms = (batch_size / tok_s) * 1000 if tok_s > 0 else float('inf')
            memory_gb = (self.model_params * 2 + batch_size * seq_len * 1024) / 1e9

            results.append({
                "seq_len": seq_len,
                "tok_s": round(tok_s, 2),
                "latency_ms": round(latency_ms, 2),
                "memory_gb": round(memory_gb, 2)
            })

        return results

    def optimal_batch_size(self, seq_len: int, memory_budget_gb: float,
                          latency_target_ms: Optional[float] = None) -> int:
        """Find optimal batch size given memory and latency constraints."""
        results = self.sweep_batch_sizes(seq_len)

        # Filter by memory budget
        feasible = [r for r in results if r["memory_gb"] <= memory_budget_gb]

        if not feasible:
            return 0

        # Filter by latency if specified
        if latency_target_ms is not None:
            feasible = [r for r in feasible if r["latency_ms"] <= latency_target_ms]

        if not feasible:
            return 0

        # Return batch size with highest throughput
        best = max(feasible, key=lambda x: x["tok_s"])
        return best["batch_size"]

    def compare_hardware(self, model_params: int, hardware_list: List[HardwareProfile],
                        seq_len: int = 512) -> List[Dict]:
        """Compare performance across different hardware configurations."""
        results = []

        for hw in hardware_list:
            estimator = PerformanceEstimator(model_params, hw)
            tok_s_decode = estimator.tokens_per_second_decode(1, seq_len)
            ttft = estimator.time_to_first_token(seq_len)
            itl = estimator.inter_token_latency()

            results.append({
                "hardware": hw.name,
                "tok_s_decode": round(tok_s_decode, 2),
                "ttft_ms": round(ttft, 2),
                "itl_ms": round(itl, 2),
                "memory_gb": hw.memory_gb,
                "chip_type": hw.chip_type
            })

        return results

    def format_report(self, sweep_results: List[Dict]) -> str:
        """Format sweep results as ASCII table."""
        if not sweep_results:
            return "No results to display"

        # Determine columns
        headers = list(sweep_results[0].keys())

        # Calculate column widths
        widths = {h: len(h) for h in headers}
        for row in sweep_results:
            for h in headers:
                widths[h] = max(widths[h], len(str(row[h])))

        # Build table
        lines = []

        # Header
        header_line = " | ".join(h.ljust(widths[h]) for h in headers)
        lines.append(header_line)
        lines.append("-" * len(header_line))

        # Rows
        for row in sweep_results:
            row_line = " | ".join(str(row[h]).ljust(widths[h]) for h in headers)
            lines.append(row_line)

        return "\n".join(lines)


class DeploymentPlanner:
    """Plan production deployment configurations."""

    def __init__(self, model_params: int, num_layers: int, hidden_size: int,
                 num_kv_heads: int, head_dim: int):
        self.model_params = model_params
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.memory_planner = MemoryPlanner(
            model_params, num_layers, hidden_size, num_kv_heads, head_dim
        )

    def plan_deployment(self, hardware: HardwareProfile, target_qps: float,
                       avg_prompt_len: int, avg_output_len: int) -> Dict:
        """Create deployment plan for target QPS.

        Returns:
            Dict with feasibility, batch_size, memory_usage, estimated_qps, bottleneck
        """
        estimator = PerformanceEstimator(self.model_params, hardware)

        # Calculate tokens per second per request
        # TTFT + (output_len - 1) * ITL
        ttft_s = estimator.time_to_first_token(avg_prompt_len) / 1000
        itl_s = estimator.inter_token_latency() / 1000
        time_per_request = ttft_s + (avg_output_len - 1) * itl_s

        # Max QPS for single request at a time
        max_qps_serial = 1 / time_per_request if time_per_request > 0 else 0

        # Calculate required batch size
        if max_qps_serial >= target_qps:
            required_batch = 1
        else:
            # Need batching
            required_batch = math.ceil(target_qps * time_per_request)

        # Check memory feasibility
        max_batch = self.memory_planner.max_batch_size(
            hardware.memory_gb * 0.9,  # 90% of available memory
            avg_prompt_len + avg_output_len
        )

        if required_batch > max_batch:
            feasible = False
            batch_size = max_batch
            estimated_qps = max_batch / time_per_request if time_per_request > 0 else 0
            bottleneck = "memory"
        else:
            feasible = True
            batch_size = required_batch
            estimated_qps = target_qps

            # Check if compute-bound
            if estimator.is_compute_bound(batch_size, avg_prompt_len, "prefill"):
                bottleneck = "compute"
            else:
                bottleneck = "memory_bandwidth"

        memory_usage = self.memory_planner.total_memory(
            batch_size, avg_prompt_len + avg_output_len
        ) / 1e9

        return {
            "feasible": feasible,
            "batch_size": batch_size,
            "memory_usage_gb": round(memory_usage, 2),
            "estimated_qps": round(estimated_qps, 2),
            "bottleneck": bottleneck,
            "hardware": hardware.name
        }

    def scaling_analysis(self, hardware: HardwareProfile,
                        qps_targets: List[float]) -> List[Dict]:
        """Analyze scaling across different QPS targets."""
        results = []

        for qps in qps_targets:
            plan = self.plan_deployment(hardware, qps, avg_prompt_len=512, avg_output_len=128)
            plan["target_qps"] = qps
            results.append(plan)

        return results

    def cost_estimate(self, hardware: HardwareProfile, hours: float = 1) -> Dict:
        """Estimate deployment cost (placeholder pricing)."""
        # Rough cloud pricing per hour (illustrative)
        pricing = {
            "A100 40GB": 3.0,
            "A100 80GB": 4.0,
            "H100": 8.0,
            "M1": 0.5,
            "M1 Pro": 0.7,
            "M1 Max": 1.0,
            "M1 Ultra": 2.0,
            "M2": 0.6,
            "M2 Pro": 0.8,
            "M2 Max": 1.2,
            "M3": 0.65,
            "M3 Pro": 0.85,
            "M3 Max": 1.3,
            "M4": 0.7,
            "M4 Pro": 0.9,
            "M4 Max": 1.4
        }

        hourly_cost = pricing.get(hardware.name, 1.0)
        total_cost = hourly_cost * hours

        # Estimate tokens generated (rough)
        estimator = PerformanceEstimator(self.model_params, hardware)
        tok_s = estimator.tokens_per_second_decode(1, 512)
        tokens_generated = tok_s * hours * 3600
        cost_per_1k = (total_cost / tokens_generated * 1000) if tokens_generated > 0 else 0

        return {
            "hardware_cost": round(total_cost, 2),
            "tokens_generated": int(tokens_generated),
            "cost_per_1k_tokens": round(cost_per_1k, 6)
        }

    def recommend_hardware(self, target_qps: float, model_params: int) -> str:
        """Recommend best hardware from presets for target QPS."""
        presets = [
            HardwareProfile.m1(),
            HardwareProfile.m1_pro(),
            HardwareProfile.m1_max(),
            HardwareProfile.m2(),
            HardwareProfile.m2_pro(),
            HardwareProfile.m2_max(),
            HardwareProfile.m3(),
            HardwareProfile.m3_pro(),
            HardwareProfile.m3_max(),
            HardwareProfile.m4(),
            HardwareProfile.m4_pro(),
            HardwareProfile.m4_max(),
            HardwareProfile.a100_40gb(),
            HardwareProfile.a100_80gb(),
            HardwareProfile.h100()
        ]

        feasible = []

        for hw in presets:
            plan = self.plan_deployment(hw, target_qps, avg_prompt_len=512, avg_output_len=128)
            if plan["feasible"]:
                # Add cost factor
                cost = self.cost_estimate(hw, hours=1)
                plan["cost_per_1k"] = cost["cost_per_1k_tokens"]
                feasible.append((hw, plan))

        if not feasible:
            return "No hardware meets requirements"

        # Rank by cost efficiency
        best = min(feasible, key=lambda x: x[1]["cost_per_1k"])
        return best[0].name

    def format_deployment_plan(self, plan: Dict) -> str:
        """Format deployment plan as readable multi-line string."""
        lines = [
            f"Deployment Plan for {plan.get('hardware', 'Unknown')}",
            "=" * 50,
            f"Feasible: {plan['feasible']}",
            f"Batch Size: {plan['batch_size']}",
            f"Memory Usage: {plan['memory_usage_gb']:.2f} GB",
            f"Estimated QPS: {plan['estimated_qps']:.2f}",
            f"Bottleneck: {plan['bottleneck']}"
        ]

        if "target_qps" in plan:
            lines.insert(3, f"Target QPS: {plan['target_qps']:.2f}")

        return "\n".join(lines)
