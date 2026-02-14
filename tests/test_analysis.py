"""Tests for Architecture Analysis Module"""

import sys
sys.path.insert(0, '.')

import pytest
from tiny_llm_enhanced.analysis import (
    ModelConfig,
    AttentionAnalyzer,
    LayerAnalyzer,
    ServingAnalyzer,
    ArchitectureComparator,
)


class TestModelConfig:
    """Test ModelConfig class."""

    def test_qwen2_0_5b_preset(self):
        """Test Qwen2 0.5B preset creation."""
        config = ModelConfig.qwen2_0_5b()
        assert config.name == "Qwen2-0.5B"
        assert config.hidden_size == 896
        assert config.num_heads == 14
        assert config.num_kv_heads == 2
        assert config.num_layers == 24
        assert config.vocab_size == 151936

    def test_qwen2_1_5b_preset(self):
        """Test Qwen2 1.5B preset creation."""
        config = ModelConfig.qwen2_1_5b()
        assert config.name == "Qwen2-1.5B"
        assert config.hidden_size == 1536
        assert config.num_heads == 12

    def test_qwen2_7b_preset(self):
        """Test Qwen2 7B preset creation."""
        config = ModelConfig.qwen2_7b()
        assert config.name == "Qwen2-7B"
        assert config.hidden_size == 3584

    def test_qwen3_0_6b_preset(self):
        """Test Qwen3 0.6B preset creation."""
        config = ModelConfig.qwen3_0_6b()
        assert config.name == "Qwen3-0.6B"
        assert config.hidden_size == 1024

    def test_qwen3_1_7b_preset(self):
        """Test Qwen3 1.7B preset creation."""
        config = ModelConfig.qwen3_1_7b()
        assert config.name == "Qwen3-1.7B"

    def test_qwen3_4b_preset(self):
        """Test Qwen3 4B preset creation."""
        config = ModelConfig.qwen3_4b()
        assert config.name == "Qwen3-4B"
        assert config.num_layers == 40

    def test_parameter_count(self):
        """Test parameter count calculation."""
        config = ModelConfig.qwen2_0_5b()
        params = config.parameter_count()
        assert params > 0
        # Should be roughly 0.5B (allowing for vocab size padding)
        assert 400_000_000 < params < 700_000_000

    def test_parameter_breakdown(self):
        """Test parameter breakdown by component."""
        config = ModelConfig.qwen2_0_5b()
        breakdown = config.parameter_breakdown()

        assert "embedding" in breakdown
        assert "attention" in breakdown
        assert "mlp" in breakdown
        assert "norm" in breakdown
        assert "lm_head" in breakdown

        # All should be positive
        assert all(v > 0 for v in breakdown.values())

        # Sum should match total
        assert sum(breakdown.values()) == config.parameter_count()

    def test_memory_bytes_fp16(self):
        """Test memory calculation for fp16."""
        config = ModelConfig.qwen2_0_5b()
        memory = config.memory_bytes(dtype_bytes=2)
        assert memory == config.parameter_count() * 2

    def test_memory_bytes_fp32(self):
        """Test memory calculation for fp32."""
        config = ModelConfig.qwen2_0_5b()
        memory = config.memory_bytes(dtype_bytes=4)
        assert memory == config.parameter_count() * 4


class TestAttentionAnalyzer:
    """Test AttentionAnalyzer class."""

    def test_initialization(self):
        """Test AttentionAnalyzer initialization."""
        config = ModelConfig.qwen2_0_5b()
        analyzer = AttentionAnalyzer(config)
        assert analyzer.config == config

    def test_flops_per_token(self):
        """Test FLOPs calculation per token."""
        config = ModelConfig.qwen2_0_5b()
        analyzer = AttentionAnalyzer(config)

        flops_1 = analyzer.flops_per_token(1)
        flops_100 = analyzer.flops_per_token(100)

        # FLOPs should grow with seq_len
        assert flops_100 > flops_1
        assert flops_1 > 0

    def test_kv_cache_size_bytes(self):
        """Test KV cache size calculation."""
        config = ModelConfig.qwen2_0_5b()
        analyzer = AttentionAnalyzer(config)

        kv_1 = analyzer.kv_cache_size_bytes(1)
        kv_100 = analyzer.kv_cache_size_bytes(100)

        # Cache grows linearly with seq_len
        assert kv_100 == kv_1 * 100
        assert kv_1 > 0

    def test_kv_cache_growth_rate(self):
        """Test KV cache growth rate."""
        config = ModelConfig.qwen2_0_5b()
        analyzer = AttentionAnalyzer(config)

        growth = analyzer.kv_cache_growth_rate()
        kv_1 = analyzer.kv_cache_size_bytes(1)

        # Growth rate should match difference
        assert growth == kv_1

    def test_gqa_efficiency(self):
        """Test GQA efficiency calculation."""
        config = ModelConfig.qwen2_0_5b()
        analyzer = AttentionAnalyzer(config)

        efficiency = analyzer.gqa_efficiency()
        expected = config.num_kv_heads / config.num_heads

        assert efficiency == expected
        assert 0 < efficiency <= 1

    def test_attention_memory_profile(self):
        """Test attention memory profiling."""
        config = ModelConfig.qwen2_0_5b()
        analyzer = AttentionAnalyzer(config)

        seq_lengths = [64, 128, 256, 512]
        profile = analyzer.attention_memory_profile(seq_lengths)

        assert len(profile) == len(seq_lengths)
        for i, entry in enumerate(profile):
            assert entry["seq_len"] == seq_lengths[i]
            assert entry["kv_bytes"] > 0
            assert entry["attention_matrix_bytes"] > 0

    def test_recommend_max_seq_len(self):
        """Test max seq_len recommendation."""
        config = ModelConfig.qwen2_0_5b()
        analyzer = AttentionAnalyzer(config)

        # Small budget
        max_seq_small = analyzer.recommend_max_seq_len(0.1)  # 100MB
        # Large budget
        max_seq_large = analyzer.recommend_max_seq_len(10.0)  # 10GB

        assert max_seq_small > 0
        assert max_seq_large > max_seq_small

        # Verify it fits in budget
        kv_bytes = analyzer.kv_cache_size_bytes(max_seq_small)
        assert kv_bytes <= 0.1 * 1024**3


class TestLayerAnalyzer:
    """Test LayerAnalyzer class."""

    def test_initialization(self):
        """Test LayerAnalyzer initialization."""
        config = ModelConfig.qwen2_0_5b()
        analyzer = LayerAnalyzer(config)
        assert analyzer.config == config

    def test_layer_breakdown(self):
        """Test layer component breakdown."""
        config = ModelConfig.qwen2_0_5b()
        analyzer = LayerAnalyzer(config)

        breakdown = analyzer.layer_breakdown()

        expected_components = [
            "attention_qkv_proj",
            "attention_output_proj",
            "mlp_gate_up",
            "mlp_down",
            "rms_norm_attention",
            "rms_norm_mlp",
        ]

        for comp in expected_components:
            assert comp in breakdown
            assert "params" in breakdown[comp]
            assert "flops_per_token" in breakdown[comp]
            assert "memory_bytes" in breakdown[comp]
            assert all(v > 0 for v in breakdown[comp].values())

    def test_total_flops_per_token(self):
        """Test total FLOPs calculation."""
        config = ModelConfig.qwen2_0_5b()
        analyzer = LayerAnalyzer(config)

        total_flops = analyzer.total_flops_per_token()
        assert total_flops > 0

        # Should be in reasonable range for 0.5B model
        assert total_flops > 5e8  # At least 500M FLOPs
        assert total_flops < 1e12  # Less than 1T FLOPs

    def test_bottleneck_analysis(self):
        """Test bottleneck identification."""
        config = ModelConfig.qwen2_0_5b()
        analyzer = LayerAnalyzer(config)

        bottlenecks = analyzer.bottleneck_analysis()

        assert "memory_bottleneck" in bottlenecks
        assert "compute_bottleneck" in bottlenecks
        assert isinstance(bottlenecks["memory_bottleneck"], str)
        assert isinstance(bottlenecks["compute_bottleneck"], str)

    def test_quantization_savings(self):
        """Test quantization savings calculation."""
        config = ModelConfig.qwen2_0_5b()
        analyzer = LayerAnalyzer(config)

        savings_4bit = analyzer.quantization_savings(bits=4)
        savings_8bit = analyzer.quantization_savings(bits=8)

        for comp_name in savings_4bit:
            assert "original_bytes" in savings_4bit[comp_name]
            assert "quantized_bytes" in savings_4bit[comp_name]
            assert "savings_bytes" in savings_4bit[comp_name]

            # 4-bit should save more than 8-bit
            assert savings_4bit[comp_name]["savings_bytes"] > savings_8bit[comp_name]["savings_bytes"]


class TestServingAnalyzer:
    """Test ServingAnalyzer class."""

    def test_initialization(self):
        """Test ServingAnalyzer initialization."""
        config = ModelConfig.qwen2_0_5b()
        analyzer = ServingAnalyzer(config)
        assert analyzer.config == config

    def test_prefill_cost(self):
        """Test prefill cost analysis."""
        config = ModelConfig.qwen2_0_5b()
        analyzer = ServingAnalyzer(config)

        cost_10 = analyzer.prefill_cost(10)
        cost_100 = analyzer.prefill_cost(100)

        assert "flops" in cost_10
        assert "memory_peak" in cost_10
        assert "estimated_time_ms" in cost_10

        # Longer prompt should cost more
        assert cost_100["flops"] > cost_10["flops"]
        assert cost_100["memory_peak"] > cost_10["memory_peak"]

    def test_decode_cost(self):
        """Test decode cost analysis."""
        config = ModelConfig.qwen2_0_5b()
        analyzer = ServingAnalyzer(config)

        cost_10 = analyzer.decode_cost(10)
        cost_100 = analyzer.decode_cost(100)

        assert "flops_per_token" in cost_10
        assert "kv_cache_bytes" in cost_10
        assert "estimated_time_ms" in cost_10

        # Longer sequence should have higher KV cache
        assert cost_100["kv_cache_bytes"] > cost_10["kv_cache_bytes"]

    def test_speculative_decode_analysis(self):
        """Test speculative decoding analysis."""
        target_config = ModelConfig.qwen2_1_5b()
        draft_config = ModelConfig.qwen2_0_5b()
        analyzer = ServingAnalyzer(target_config)

        analysis = analyzer.speculative_decode_analysis(
            draft_config=draft_config,
            num_drafts=4,
            accept_rate=0.7
        )

        assert "speedup" in analysis
        assert "overhead" in analysis
        assert "net_benefit" in analysis

        # With good acceptance rate, should have positive benefit
        assert analysis["speedup"] > 0

    def test_batch_throughput(self):
        """Test batch throughput analysis."""
        config = ModelConfig.qwen2_0_5b()
        analyzer = ServingAnalyzer(config)

        throughput = analyzer.batch_throughput(batch_size=4, avg_seq_len=100)

        assert "tokens_per_second" in throughput
        assert "memory_total" in throughput
        assert "utilization" in throughput

        assert throughput["tokens_per_second"] > 0
        assert throughput["memory_total"] > 0

    def test_continuous_batching_benefit(self):
        """Test continuous batching benefit analysis."""
        config = ModelConfig.qwen2_0_5b()
        analyzer = ServingAnalyzer(config)

        benefit = analyzer.continuous_batching_benefit(
            num_requests=8,
            avg_prompt_len=50,
            avg_output_len=100
        )

        assert "static_time_ms" in benefit
        assert "continuous_time_ms" in benefit
        assert "speedup" in benefit
        assert "efficiency_gain" in benefit

        # Continuous batching should be faster
        assert benefit["speedup"] >= 1.0


class TestArchitectureComparator:
    """Test ArchitectureComparator class."""

    def test_compare(self):
        """Test model comparison."""
        configs = [
            ModelConfig.qwen2_0_5b(),
            ModelConfig.qwen2_1_5b(),
            ModelConfig.qwen3_0_6b(),
        ]
        comparator = ArchitectureComparator()

        comparison = comparator.compare(configs)

        assert len(comparison) == 3
        for result in comparison:
            assert "name" in result
            assert "parameters" in result
            assert "memory_gb" in result
            assert "gqa_efficiency" in result
            assert "flops_per_token" in result

    def test_efficiency_score(self):
        """Test efficiency scoring."""
        config = ModelConfig.qwen2_0_5b()
        comparator = ArchitectureComparator()

        score = comparator.efficiency_score(config)

        assert 0 <= score <= 100
        assert isinstance(score, float)

    def test_efficiency_score_comparison(self):
        """Test that smaller models score better."""
        small_config = ModelConfig.qwen2_0_5b()
        large_config = ModelConfig.qwen2_7b()
        comparator = ArchitectureComparator()

        small_score = comparator.efficiency_score(small_config)
        large_score = comparator.efficiency_score(large_config)

        # Smaller model should score higher (more efficient)
        assert small_score > large_score

    def test_recommend_for_hardware_small_memory(self):
        """Test hardware recommendation with small memory."""
        comparator = ArchitectureComparator()

        # 2GB memory
        recommended = comparator.recommend_for_hardware(memory_gb=2.0)

        # Should recommend a small model
        assert recommended.parameter_count() < 1_000_000_000

    def test_recommend_for_hardware_large_memory(self):
        """Test hardware recommendation with large memory."""
        comparator = ArchitectureComparator()

        # 20GB memory
        recommended = comparator.recommend_for_hardware(memory_gb=20.0)

        # Should recommend a larger model
        assert recommended.parameter_count() > 1_000_000_000

    def test_recommend_for_hardware_with_compute(self):
        """Test hardware recommendation with compute constraint."""
        comparator = ArchitectureComparator()

        recommended = comparator.recommend_for_hardware(
            memory_gb=10.0,
            compute_tflops=5.0
        )

        assert recommended is not None
        assert isinstance(recommended, ModelConfig)

    def test_format_report(self):
        """Test report formatting."""
        configs = [
            ModelConfig.qwen2_0_5b(),
            ModelConfig.qwen2_1_5b(),
        ]
        comparator = ArchitectureComparator()

        report = comparator.format_report(configs)

        assert isinstance(report, str)
        assert len(report) > 0
        # Should contain model names
        assert "Qwen2-0.5B" in report
        assert "Qwen2-1.5B" in report
        # Should contain headers
        assert "Model" in report
        assert "Params" in report
        assert "Memory" in report

    def test_all_presets_comparable(self):
        """Test that all presets can be compared."""
        configs = [
            ModelConfig.qwen2_0_5b(),
            ModelConfig.qwen2_1_5b(),
            ModelConfig.qwen2_7b(),
            ModelConfig.qwen3_0_6b(),
            ModelConfig.qwen3_1_7b(),
            ModelConfig.qwen3_4b(),
        ]
        comparator = ArchitectureComparator()

        comparison = comparator.compare(configs)
        assert len(comparison) == 6

        report = comparator.format_report(configs)
        assert all(config.name in report for config in configs)


class TestIntegration:
    """Integration tests across modules."""

    def test_full_analysis_pipeline(self):
        """Test complete analysis workflow."""
        config = ModelConfig.qwen2_1_5b()

        # Create all analyzers
        attn_analyzer = AttentionAnalyzer(config)
        layer_analyzer = LayerAnalyzer(config)
        serving_analyzer = ServingAnalyzer(config)

        # Run various analyses
        params = config.parameter_count()
        gqa_eff = attn_analyzer.gqa_efficiency()
        flops = layer_analyzer.total_flops_per_token()
        prefill = serving_analyzer.prefill_cost(128)
        decode = serving_analyzer.decode_cost(128)

        # All should succeed
        assert params > 0
        assert 0 < gqa_eff <= 1
        assert flops > 0
        assert prefill["flops"] > 0
        assert decode["flops_per_token"] > 0

    def test_cross_model_comparison(self):
        """Test comparison across model families."""
        qwen2 = ModelConfig.qwen2_1_5b()
        qwen3 = ModelConfig.qwen3_1_7b()

        comparator = ArchitectureComparator()
        comparison = comparator.compare([qwen2, qwen3])

        # Both should have valid metrics
        assert len(comparison) == 2
        for result in comparison:
            assert result["parameters"] > 0
            assert result["memory_gb"] > 0
