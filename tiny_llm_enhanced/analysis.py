"""Architecture Analysis Module for tiny-llm

Pure-Python analysis of LLM serving architectures without MLX dependency.
Provides model profiling, memory estimation, and serving optimization insights.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math


@dataclass
class ModelConfig:
    """Configuration for LLM model architecture."""

    name: str
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    num_layers: int
    vocab_size: int
    intermediate_size: int
    max_seq_len: int
    rope_theta: float = 10000.0

    @classmethod
    def qwen2_0_5b(cls) -> 'ModelConfig':
        """Qwen2 0.5B configuration."""
        return cls(
            name="Qwen2-0.5B",
            hidden_size=896,
            num_heads=14,
            num_kv_heads=2,
            head_dim=64,
            num_layers=24,
            vocab_size=151936,
            intermediate_size=4864,
            max_seq_len=32768,
            rope_theta=1000000.0
        )

    @classmethod
    def qwen2_1_5b(cls) -> 'ModelConfig':
        """Qwen2 1.5B configuration."""
        return cls(
            name="Qwen2-1.5B",
            hidden_size=1536,
            num_heads=12,
            num_kv_heads=2,
            head_dim=128,
            num_layers=28,
            vocab_size=151936,
            intermediate_size=8960,
            max_seq_len=32768,
            rope_theta=1000000.0
        )

    @classmethod
    def qwen2_7b(cls) -> 'ModelConfig':
        """Qwen2 7B configuration."""
        return cls(
            name="Qwen2-7B",
            hidden_size=3584,
            num_heads=28,
            num_kv_heads=4,
            head_dim=128,
            num_layers=28,
            vocab_size=152064,
            intermediate_size=18944,
            max_seq_len=131072,
            rope_theta=1000000.0
        )

    @classmethod
    def qwen3_0_6b(cls) -> 'ModelConfig':
        """Qwen3 0.6B configuration."""
        return cls(
            name="Qwen3-0.6B",
            hidden_size=1024,
            num_heads=16,
            num_kv_heads=2,
            head_dim=64,
            num_layers=28,
            vocab_size=151936,
            intermediate_size=2816,
            max_seq_len=32768,
            rope_theta=1000000.0
        )

    @classmethod
    def qwen3_1_7b(cls) -> 'ModelConfig':
        """Qwen3 1.7B configuration."""
        return cls(
            name="Qwen3-1.7B",
            hidden_size=1536,
            num_heads=12,
            num_kv_heads=2,
            head_dim=128,
            num_layers=28,
            vocab_size=151936,
            intermediate_size=8960,
            max_seq_len=32768,
            rope_theta=1000000.0
        )

    @classmethod
    def qwen3_4b(cls) -> 'ModelConfig':
        """Qwen3 4B configuration."""
        return cls(
            name="Qwen3-4B",
            hidden_size=2048,
            num_heads=16,
            num_kv_heads=2,
            head_dim=128,
            num_layers=40,
            vocab_size=151936,
            intermediate_size=11008,
            max_seq_len=32768,
            rope_theta=1000000.0
        )

    def parameter_count(self) -> int:
        """Calculate total parameter count."""
        breakdown = self.parameter_breakdown()
        return sum(breakdown.values())

    def parameter_breakdown(self) -> Dict[str, int]:
        """Calculate parameter count breakdown by component."""
        # Embedding layer
        embedding = self.vocab_size * self.hidden_size

        # Per-layer components
        # Attention: Q, K, V projections + output projection
        attn_qkv = (
            self.hidden_size * self.num_heads * self.head_dim +  # Q
            self.hidden_size * self.num_kv_heads * self.head_dim +  # K
            self.hidden_size * self.num_kv_heads * self.head_dim  # V
        )
        attn_out = self.num_heads * self.head_dim * self.hidden_size
        attention = (attn_qkv + attn_out) * self.num_layers

        # MLP: gate, up, down projections
        mlp_gate_up = 2 * self.hidden_size * self.intermediate_size
        mlp_down = self.intermediate_size * self.hidden_size
        mlp = (mlp_gate_up + mlp_down) * self.num_layers

        # RMSNorm: one before attention, one before MLP
        norm = 2 * self.hidden_size * self.num_layers

        # Output layer
        lm_head = self.hidden_size * self.vocab_size

        return {
            "embedding": embedding,
            "attention": attention,
            "mlp": mlp,
            "norm": norm,
            "lm_head": lm_head,
        }

    def memory_bytes(self, dtype_bytes: int = 2) -> int:
        """Calculate model memory in bytes.

        Args:
            dtype_bytes: Bytes per parameter (2 for fp16/bf16, 4 for fp32)
        """
        return self.parameter_count() * dtype_bytes


class AttentionAnalyzer:
    """Analyze attention mechanism costs and memory."""

    def __init__(self, config: ModelConfig):
        self.config = config

    def flops_per_token(self, seq_len: int) -> int:
        """Calculate FLOPs for one token's attention across all layers.

        For each layer:
        - Q @ K^T: seq_len * head_dim operations per head
        - softmax: ~3 * seq_len operations per head (exp + sum + div)
        - attn @ V: seq_len * head_dim operations per head
        """
        flops_per_head = (
            2 * seq_len * self.config.head_dim +  # Q @ K^T (matmul)
            3 * seq_len +  # softmax
            2 * seq_len * self.config.head_dim  # attn @ V (matmul)
        )
        flops_per_layer = flops_per_head * self.config.num_heads
        return flops_per_layer * self.config.num_layers

    def kv_cache_size_bytes(self, seq_len: int, dtype_bytes: int = 2) -> int:
        """Calculate KV cache memory for given sequence length.

        Args:
            seq_len: Sequence length to cache
            dtype_bytes: Bytes per element (2 for fp16/bf16)
        """
        # K and V for each layer: seq_len * num_kv_heads * head_dim
        kv_per_layer = 2 * seq_len * self.config.num_kv_heads * self.config.head_dim
        return kv_per_layer * self.config.num_layers * dtype_bytes

    def kv_cache_growth_rate(self, dtype_bytes: int = 2) -> int:
        """Calculate bytes added to KV cache per new token."""
        # Each new token adds K and V across all layers
        elements_per_token = 2 * self.config.num_kv_heads * self.config.head_dim * self.config.num_layers
        return elements_per_token * dtype_bytes

    def gqa_efficiency(self) -> float:
        """Calculate GQA (Grouped Query Attention) efficiency ratio.

        Returns ratio of num_kv_heads/num_heads (lower = more efficient).
        """
        return self.config.num_kv_heads / self.config.num_heads

    def attention_memory_profile(self, seq_lengths: List[int]) -> List[Dict[str, int]]:
        """Generate memory profile across different sequence lengths.

        Args:
            seq_lengths: List of sequence lengths to profile

        Returns:
            List of dicts with seq_len, kv_bytes, attention_matrix_bytes
        """
        profiles = []
        for seq_len in seq_lengths:
            kv_bytes = self.kv_cache_size_bytes(seq_len)
            # Attention matrix: num_heads * seq_len * seq_len per layer
            attn_matrix_bytes = (
                self.config.num_heads * seq_len * seq_len *
                self.config.num_layers * 2  # fp16
            )
            profiles.append({
                "seq_len": seq_len,
                "kv_bytes": kv_bytes,
                "attention_matrix_bytes": attn_matrix_bytes,
            })
        return profiles

    def recommend_max_seq_len(self, memory_budget_gb: float, dtype_bytes: int = 2) -> int:
        """Recommend maximum sequence length for given memory budget.

        Args:
            memory_budget_gb: Available memory in GB
            dtype_bytes: Bytes per element

        Returns:
            Maximum sequence length that fits in budget
        """
        memory_budget_bytes = memory_budget_gb * 1024**3

        # Binary search for max seq_len
        low, high = 1, self.config.max_seq_len
        result = 1

        while low <= high:
            mid = (low + high) // 2
            kv_bytes = self.kv_cache_size_bytes(mid, dtype_bytes)

            if kv_bytes <= memory_budget_bytes:
                result = mid
                low = mid + 1
            else:
                high = mid - 1

        return result


class LayerAnalyzer:
    """Analyze per-layer computation and memory breakdown."""

    def __init__(self, config: ModelConfig):
        self.config = config

    def layer_breakdown(self) -> Dict[str, Dict[str, int]]:
        """Break down single layer by component.

        Returns:
            Dict mapping component name to {params, flops_per_token, memory_bytes}
        """
        h = self.config.hidden_size
        n_heads = self.config.num_heads
        n_kv_heads = self.config.num_kv_heads
        head_dim = self.config.head_dim
        inter_size = self.config.intermediate_size

        breakdown = {}

        # Attention QKV projection
        qkv_params = (
            h * n_heads * head_dim +  # Q
            h * n_kv_heads * head_dim +  # K
            h * n_kv_heads * head_dim  # V
        )
        qkv_flops = 2 * qkv_params  # matmul
        breakdown["attention_qkv_proj"] = {
            "params": qkv_params,
            "flops_per_token": qkv_flops,
            "memory_bytes": qkv_params * 2,
        }

        # Attention output projection
        out_params = n_heads * head_dim * h
        out_flops = 2 * out_params
        breakdown["attention_output_proj"] = {
            "params": out_params,
            "flops_per_token": out_flops,
            "memory_bytes": out_params * 2,
        }

        # MLP gate + up projections
        gate_up_params = 2 * h * inter_size
        gate_up_flops = 2 * gate_up_params
        breakdown["mlp_gate_up"] = {
            "params": gate_up_params,
            "flops_per_token": gate_up_flops,
            "memory_bytes": gate_up_params * 2,
        }

        # MLP down projection
        down_params = inter_size * h
        down_flops = 2 * down_params
        breakdown["mlp_down"] = {
            "params": down_params,
            "flops_per_token": down_flops,
            "memory_bytes": down_params * 2,
        }

        # RMSNorm before attention
        norm_params = h
        norm_flops = 5 * h  # mean, variance, normalize
        breakdown["rms_norm_attention"] = {
            "params": norm_params,
            "flops_per_token": norm_flops,
            "memory_bytes": norm_params * 2,
        }

        # RMSNorm before MLP
        breakdown["rms_norm_mlp"] = {
            "params": norm_params,
            "flops_per_token": norm_flops,
            "memory_bytes": norm_params * 2,
        }

        return breakdown

    def total_flops_per_token(self) -> int:
        """Calculate total FLOPs for full forward pass per token."""
        breakdown = self.layer_breakdown()
        flops_per_layer = sum(comp["flops_per_token"] for comp in breakdown.values())

        # Add attention computation (Q@K^T, softmax, @V)
        attention_analyzer = AttentionAnalyzer(self.config)
        # Use seq_len=1 for decode step
        attn_flops_per_layer = attention_analyzer.flops_per_token(1) // self.config.num_layers

        total_per_layer = flops_per_layer + attn_flops_per_layer

        # Embedding lookup and LM head
        lm_head_flops = 2 * self.config.hidden_size * self.config.vocab_size

        return total_per_layer * self.config.num_layers + lm_head_flops

    def bottleneck_analysis(self) -> Dict[str, str]:
        """Identify which component dominates compute/memory.

        Returns:
            Dict with 'memory_bottleneck' and 'compute_bottleneck'
        """
        breakdown = self.layer_breakdown()

        # Find memory bottleneck
        max_memory_comp = max(breakdown.items(), key=lambda x: x[1]["memory_bytes"])
        memory_bottleneck = max_memory_comp[0]

        # Find compute bottleneck
        max_flops_comp = max(breakdown.items(), key=lambda x: x[1]["flops_per_token"])
        compute_bottleneck = max_flops_comp[0]

        return {
            "memory_bottleneck": memory_bottleneck,
            "compute_bottleneck": compute_bottleneck,
        }

    def quantization_savings(self, bits: int = 4) -> Dict[str, Dict[str, int]]:
        """Calculate memory reduction from quantization.

        Args:
            bits: Quantization bits (4, 8, etc.)

        Returns:
            Dict with original_bytes, quantized_bytes, savings_bytes per component
        """
        breakdown = self.layer_breakdown()
        bytes_per_param_quant = bits / 8

        savings = {}
        for comp_name, comp_data in breakdown.items():
            original = comp_data["memory_bytes"]
            quantized = int(comp_data["params"] * bytes_per_param_quant)
            savings[comp_name] = {
                "original_bytes": original,
                "quantized_bytes": quantized,
                "savings_bytes": original - quantized,
            }

        return savings


class ServingAnalyzer:
    """Analyze LLM serving performance characteristics."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.layer_analyzer = LayerAnalyzer(config)
        self.attention_analyzer = AttentionAnalyzer(config)

    def prefill_cost(self, prompt_length: int) -> Dict[str, float]:
        """Analyze prefill phase cost.

        Args:
            prompt_length: Number of prompt tokens

        Returns:
            Dict with flops, memory_peak, estimated_time_ms
        """
        # FLOPs grow quadratically with prompt length due to attention
        flops_per_token = self.layer_analyzer.total_flops_per_token()
        # Prefill processes all tokens but attention cost grows
        total_flops = 0
        for i in range(1, prompt_length + 1):
            total_flops += flops_per_token + self.attention_analyzer.flops_per_token(i)

        # Memory: model + attention matrices + KV cache
        model_bytes = self.config.memory_bytes()
        kv_bytes = self.attention_analyzer.kv_cache_size_bytes(prompt_length)
        # Peak attention matrix for full prompt
        attn_matrix_bytes = (
            self.config.num_heads * prompt_length * prompt_length *
            self.config.num_layers * 2
        )
        memory_peak = model_bytes + kv_bytes + attn_matrix_bytes

        # Estimate time (assume 1 TFLOPS throughput)
        tflops = 1.0
        estimated_time_ms = (total_flops / (tflops * 1e12)) * 1000

        return {
            "flops": total_flops,
            "memory_peak": memory_peak,
            "estimated_time_ms": estimated_time_ms,
        }

    def decode_cost(self, seq_len: int) -> Dict[str, float]:
        """Analyze single token decode cost.

        Args:
            seq_len: Current sequence length (context + generated)

        Returns:
            Dict with flops_per_token, kv_cache_bytes, estimated_time_ms
        """
        flops_per_token = self.layer_analyzer.total_flops_per_token()
        # Add attention cost for current seq_len
        attn_flops = self.attention_analyzer.flops_per_token(seq_len)
        total_flops = flops_per_token + attn_flops

        kv_bytes = self.attention_analyzer.kv_cache_size_bytes(seq_len)

        tflops = 1.0
        estimated_time_ms = (total_flops / (tflops * 1e12)) * 1000

        return {
            "flops_per_token": total_flops,
            "kv_cache_bytes": kv_bytes,
            "estimated_time_ms": estimated_time_ms,
        }

    def speculative_decode_analysis(
        self,
        draft_config: ModelConfig,
        num_drafts: int = 4,
        accept_rate: float = 0.7
    ) -> Dict[str, float]:
        """Analyze speculative decoding benefits.

        Args:
            draft_config: Smaller draft model configuration
            num_drafts: Number of draft tokens per iteration
            accept_rate: Average acceptance rate (0-1)

        Returns:
            Dict with speedup, overhead, net_benefit
        """
        # Cost of normal decode (target model)
        target_cost = self.decode_cost(100)["flops_per_token"]

        # Cost of speculative iteration
        draft_analyzer = ServingAnalyzer(draft_config)
        draft_cost_per_token = draft_analyzer.decode_cost(100)["flops_per_token"]

        # Draft generates num_drafts tokens
        draft_total = draft_cost_per_token * num_drafts

        # Target verifies all drafts in parallel (single forward pass)
        verify_cost = target_cost

        # Expected tokens accepted
        expected_accepted = num_drafts * accept_rate

        # Speedup calculation
        normal_cost = target_cost * expected_accepted
        speculative_cost = draft_total + verify_cost

        speedup = normal_cost / speculative_cost if speculative_cost > 0 else 1.0
        overhead = (speculative_cost - normal_cost) / normal_cost if normal_cost > 0 else 0.0
        net_benefit = speedup - 1.0

        return {
            "speedup": speedup,
            "overhead": overhead,
            "net_benefit": net_benefit,
        }

    def batch_throughput(self, batch_size: int, avg_seq_len: int) -> Dict[str, float]:
        """Analyze batch processing throughput.

        Args:
            batch_size: Number of requests in batch
            avg_seq_len: Average sequence length

        Returns:
            Dict with tokens_per_second, memory_total, utilization
        """
        # Decode cost per token
        decode_cost = self.decode_cost(avg_seq_len)
        flops_per_token = decode_cost["flops_per_token"]

        # Batching amortizes some costs but attention grows
        # Simplified: assume linear scaling with batch size
        total_flops = flops_per_token * batch_size

        # Memory: model + KV cache for all requests
        model_bytes = self.config.memory_bytes()
        kv_bytes_per_request = self.attention_analyzer.kv_cache_size_bytes(avg_seq_len)
        memory_total = model_bytes + kv_bytes_per_request * batch_size

        # Throughput (assume 1 TFLOPS)
        tflops = 1.0
        time_per_iteration_s = total_flops / (tflops * 1e12)
        tokens_per_second = batch_size / time_per_iteration_s if time_per_iteration_s > 0 else 0

        # Utilization (rough estimate based on compute intensity)
        utilization = min(1.0, total_flops / (tflops * 1e12 * 0.001))  # assume 1ms target

        return {
            "tokens_per_second": tokens_per_second,
            "memory_total": memory_total,
            "utilization": utilization,
        }

    def continuous_batching_benefit(
        self,
        num_requests: int,
        avg_prompt_len: int,
        avg_output_len: int
    ) -> Dict[str, float]:
        """Compare static vs continuous batching.

        Args:
            num_requests: Number of requests
            avg_prompt_len: Average prompt length
            avg_output_len: Average output length

        Returns:
            Dict comparing static vs continuous batching
        """
        # Static batching: all requests wait for longest
        max_total_len = avg_prompt_len + avg_output_len
        static_time = 0
        for _ in range(max_total_len):
            cost = self.decode_cost(avg_prompt_len + avg_output_len)
            static_time += cost["estimated_time_ms"]
        static_time *= num_requests  # All requests processed sequentially in worst case

        # Continuous batching: requests can finish early
        # Simplified: assume uniform distribution of completion times
        continuous_time = 0
        active_requests = num_requests
        for step in range(max_total_len):
            if step > avg_output_len:
                # Some requests finishing
                active_requests = max(1, active_requests - 1)
            cost = self.decode_cost(avg_prompt_len + step)
            continuous_time += cost["estimated_time_ms"] * active_requests / num_requests

        speedup = static_time / continuous_time if continuous_time > 0 else 1.0

        return {
            "static_time_ms": static_time,
            "continuous_time_ms": continuous_time,
            "speedup": speedup,
            "efficiency_gain": (speedup - 1.0) * 100,
        }


class ArchitectureComparator:
    """Compare multiple model architectures."""

    def compare(self, configs: List[ModelConfig]) -> List[Dict[str, any]]:
        """Generate comparison table.

        Args:
            configs: List of model configurations

        Returns:
            List of dicts with comparison metrics
        """
        results = []

        for config in configs:
            attn_analyzer = AttentionAnalyzer(config)
            layer_analyzer = LayerAnalyzer(config)

            params = config.parameter_count()
            memory_gb = config.memory_bytes() / (1024**3)
            gqa_ratio = attn_analyzer.gqa_efficiency()
            flops_per_token = layer_analyzer.total_flops_per_token()

            results.append({
                "name": config.name,
                "parameters": params,
                "memory_gb": memory_gb,
                "gqa_efficiency": gqa_ratio,
                "flops_per_token": flops_per_token,
                "hidden_size": config.hidden_size,
                "num_layers": config.num_layers,
                "max_seq_len": config.max_seq_len,
            })

        return results

    def efficiency_score(self, config: ModelConfig) -> float:
        """Calculate 0-100 efficiency score.

        Score based on:
        - GQA efficiency (lower kv_heads/heads is better)
        - Parameter efficiency (params per layer)
        - Memory efficiency (params per GB)

        Returns:
            Score from 0-100
        """
        attn_analyzer = AttentionAnalyzer(config)

        # GQA score: reward lower ratios
        gqa_ratio = attn_analyzer.gqa_efficiency()
        gqa_score = (1.0 - gqa_ratio) * 40  # 0-40 points

        # Parameter efficiency: params per layer
        params = config.parameter_count()
        params_per_layer = params / config.num_layers
        # Normalize to typical range (1M-100M per layer)
        param_score = max(0, 30 - (params_per_layer / 1e6) / 10)  # 0-30 points

        # Memory efficiency: higher is better
        memory_gb = config.memory_bytes() / (1024**3)
        memory_score = max(0, 30 - memory_gb)  # 0-30 points

        total = gqa_score + param_score + memory_score
        return min(100, max(0, total))

    def recommend_for_hardware(
        self,
        memory_gb: float,
        compute_tflops: Optional[float] = None
    ) -> ModelConfig:
        """Recommend best config for given hardware.

        Args:
            memory_gb: Available memory in GB
            compute_tflops: Optional compute capability

        Returns:
            Best matching ModelConfig
        """
        # All preset configs
        presets = [
            ModelConfig.qwen2_0_5b(),
            ModelConfig.qwen2_1_5b(),
            ModelConfig.qwen2_7b(),
            ModelConfig.qwen3_0_6b(),
            ModelConfig.qwen3_1_7b(),
            ModelConfig.qwen3_4b(),
        ]

        # Filter by memory constraint
        candidates = []
        for config in presets:
            model_memory = config.memory_bytes() / (1024**3)
            # Reserve 50% for KV cache and activations
            if model_memory * 1.5 <= memory_gb:
                candidates.append(config)

        if not candidates:
            # Return smallest if none fit
            return min(presets, key=lambda c: c.parameter_count())

        # If compute specified, prefer models that match compute/memory ratio
        if compute_tflops:
            # Higher TFLOPS can handle larger models efficiently
            candidates.sort(key=lambda c: abs(
                c.parameter_count() / 1e9 - compute_tflops / 10
            ))
        else:
            # Otherwise prefer largest that fits
            candidates.sort(key=lambda c: c.parameter_count(), reverse=True)

        return candidates[0]

    def format_report(self, configs: List[ModelConfig]) -> str:
        """Format comparison as ASCII table.

        Args:
            configs: List of configurations

        Returns:
            Multi-line string with formatted table
        """
        comparison = self.compare(configs)

        # Header
        lines = []
        lines.append("=" * 110)
        lines.append(f"{'Model':<20} {'Params':<12} {'Memory (GB)':<12} {'GQA Eff':<10} {'FLOPs/Token':<15} {'Layers':<8} {'Max Seq':<10}")
        lines.append("=" * 110)

        # Rows
        for row in comparison:
            params_str = f"{row['parameters'] / 1e9:.2f}B"
            memory_str = f"{row['memory_gb']:.2f}"
            gqa_str = f"{row['gqa_efficiency']:.3f}"
            flops_str = f"{row['flops_per_token'] / 1e9:.2f}G"
            layers_str = f"{row['num_layers']}"
            seq_str = f"{row['max_seq_len'] // 1000}k"

            lines.append(
                f"{row['name']:<20} {params_str:<12} {memory_str:<12} {gqa_str:<10} "
                f"{flops_str:<15} {layers_str:<8} {seq_str:<10}"
            )

        lines.append("=" * 110)

        # Efficiency scores
        lines.append("\nEfficiency Scores:")
        for config in configs:
            score = self.efficiency_score(config)
            lines.append(f"  {config.name:<20} {score:>5.1f}/100")

        return "\n".join(lines)
