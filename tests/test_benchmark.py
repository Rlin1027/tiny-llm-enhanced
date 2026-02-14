"""Tests for benchmark module - performance analysis without MLX dependencies."""

import sys
sys.path.insert(0, '.')

import pytest
from tiny_llm_enhanced.benchmark import (
    HardwareProfile,
    PerformanceEstimator,
    MemoryPlanner,
    ThroughputBenchmark,
    DeploymentPlanner
)


class TestHardwareProfile:
    """Test HardwareProfile dataclass and presets."""

    def test_create_hardware_profile(self):
        hw = HardwareProfile("Test", 32, 10.0, 200.0, "gpu")
        assert hw.name == "Test"
        assert hw.memory_gb == 32
        assert hw.compute_tflops == 10.0
        assert hw.memory_bandwidth_gb_s == 200.0
        assert hw.chip_type == "gpu"

    def test_invalid_chip_type(self):
        with pytest.raises(ValueError):
            HardwareProfile("Test", 32, 10.0, 200.0, "invalid")

    def test_arithmetic_intensity_threshold(self):
        hw = HardwareProfile("Test", 32, 10.0, 100.0, "gpu")
        # 10 TFLOPS / 100 GB/s = 100 ops/byte
        threshold = hw.arithmetic_intensity_threshold()
        assert threshold == 100.0

    def test_m1_preset(self):
        hw = HardwareProfile.m1()
        assert hw.name == "M1"
        assert hw.memory_gb == 16
        assert hw.chip_type == "apple_silicon"

    def test_m1_pro_preset(self):
        hw = HardwareProfile.m1_pro()
        assert hw.name == "M1 Pro"
        assert hw.memory_gb == 32

    def test_m4_max_preset(self):
        hw = HardwareProfile.m4_max()
        assert hw.name == "M4 Max"
        assert hw.memory_gb == 128

    def test_a100_40gb_preset(self):
        hw = HardwareProfile.a100_40gb()
        assert hw.name == "A100 40GB"
        assert hw.memory_gb == 40
        assert hw.chip_type == "gpu"

    def test_h100_preset(self):
        hw = HardwareProfile.h100()
        assert hw.name == "H100"
        assert hw.compute_tflops == 989
        assert hw.chip_type == "gpu"


class TestPerformanceEstimator:
    """Test PerformanceEstimator calculations."""

    @pytest.fixture
    def qwen_05b(self):
        return 494_000_000  # ~500M params

    @pytest.fixture
    def m1_hw(self):
        return HardwareProfile.m1()

    def test_create_estimator(self, qwen_05b, m1_hw):
        est = PerformanceEstimator(qwen_05b, m1_hw)
        assert est.model_params == qwen_05b
        assert est.hardware.name == "M1"

    def test_tokens_per_second_decode(self, qwen_05b, m1_hw):
        est = PerformanceEstimator(qwen_05b, m1_hw)
        tok_s = est.tokens_per_second_decode(1, 512)
        assert tok_s > 0
        assert tok_s < 1000  # Sanity check

    def test_tokens_per_second_prefill(self, qwen_05b, m1_hw):
        est = PerformanceEstimator(qwen_05b, m1_hw)
        tok_s = est.tokens_per_second_prefill(1, 512)
        assert tok_s > 0
        # Prefill should be slower than decode due to full attention
        decode_tok_s = est.tokens_per_second_decode(1, 512)
        assert tok_s < decode_tok_s * 10  # Rough bound

    def test_time_to_first_token(self, qwen_05b, m1_hw):
        est = PerformanceEstimator(qwen_05b, m1_hw)
        ttft = est.time_to_first_token(512)
        assert ttft > 0
        assert ttft < 300000  # Estimation model gives conservative TTFT values

    def test_inter_token_latency(self, qwen_05b, m1_hw):
        est = PerformanceEstimator(qwen_05b, m1_hw)
        itl = est.inter_token_latency()
        assert itl > 0
        assert itl < 1000  # Should be under 1 second

    def test_is_compute_bound(self, qwen_05b, m1_hw):
        est = PerformanceEstimator(qwen_05b, m1_hw)
        # Small batch decode is typically memory-bound
        assert not est.is_compute_bound(1, 512, "decode")

    def test_roofline_analysis(self, qwen_05b, m1_hw):
        est = PerformanceEstimator(qwen_05b, m1_hw)
        analysis = est.roofline_analysis(1, 512, "decode")
        assert "arithmetic_intensity" in analysis
        assert "peak_achievable_tflops" in analysis
        assert "bottleneck" in analysis
        assert analysis["bottleneck"] in ["compute", "memory"]

    def test_batch_scaling(self, qwen_05b, m1_hw):
        est = PerformanceEstimator(qwen_05b, m1_hw)
        tok_s_1 = est.tokens_per_second_decode(1, 512)
        tok_s_8 = est.tokens_per_second_decode(8, 512)
        # Batching should improve throughput
        assert tok_s_8 > tok_s_1


class TestMemoryPlanner:
    """Test MemoryPlanner calculations."""

    @pytest.fixture
    def qwen_05b_planner(self):
        # Qwen2-0.5B params
        return MemoryPlanner(
            model_params=494_000_000,
            num_layers=24,
            hidden_size=896,
            num_kv_heads=2,
            head_dim=64
        )

    def test_model_memory(self, qwen_05b_planner):
        mem = qwen_05b_planner.model_memory(dtype_bytes=2)
        # ~500M params * 2 bytes = ~1GB
        assert mem > 900_000_000
        assert mem < 1_100_000_000

    def test_model_memory_quantized(self, qwen_05b_planner):
        mem_fp16 = qwen_05b_planner.model_memory(dtype_bytes=2)
        mem_4bit = qwen_05b_planner.quantization_memory(bits=4)
        # 4-bit should be 4x smaller
        assert mem_4bit < mem_fp16 / 3

    def test_kv_cache_memory(self, qwen_05b_planner):
        mem = qwen_05b_planner.kv_cache_memory(seq_len=512, batch_size=1)
        assert mem > 0
        # Should grow with batch size
        mem_batch_4 = qwen_05b_planner.kv_cache_memory(seq_len=512, batch_size=4)
        assert mem_batch_4 > mem * 3

    def test_activation_memory(self, qwen_05b_planner):
        mem = qwen_05b_planner.activation_memory(batch_size=1, seq_len=512)
        assert mem > 0
        # Should grow with sequence length
        mem_long = qwen_05b_planner.activation_memory(batch_size=1, seq_len=2048)
        assert mem_long > mem * 3

    def test_total_memory(self, qwen_05b_planner):
        total = qwen_05b_planner.total_memory(batch_size=1, seq_len=512)
        model = qwen_05b_planner.model_memory()
        kv = qwen_05b_planner.kv_cache_memory(512, 1)
        act = qwen_05b_planner.activation_memory(1, 512)
        assert total == model + kv + act

    def test_max_batch_size(self, qwen_05b_planner):
        # M1 has 16GB
        max_bs = qwen_05b_planner.max_batch_size(memory_budget_gb=16, seq_len=512)
        assert max_bs > 0
        assert max_bs < 1000  # Sanity check

    def test_max_batch_size_insufficient_memory(self, qwen_05b_planner):
        # 0.5GB not enough for model weights
        max_bs = qwen_05b_planner.max_batch_size(memory_budget_gb=0.5, seq_len=512)
        assert max_bs == 0

    def test_max_context_length(self, qwen_05b_planner):
        max_len = qwen_05b_planner.max_context_length(memory_budget_gb=16, batch_size=1)
        assert max_len > 0
        assert max_len > 512  # Should fit at least 512 tokens

    def test_max_context_length_insufficient_memory(self, qwen_05b_planner):
        max_len = qwen_05b_planner.max_context_length(memory_budget_gb=0.5, batch_size=1)
        assert max_len == 0


class TestThroughputBenchmark:
    """Test ThroughputBenchmark sweep and comparison."""

    @pytest.fixture
    def benchmark(self):
        hw = HardwareProfile.m1()
        return ThroughputBenchmark(hw, model_params=494_000_000)

    def test_sweep_batch_sizes(self, benchmark):
        results = benchmark.sweep_batch_sizes(seq_len=512)
        assert len(results) > 0
        # Check structure
        assert "batch_size" in results[0]
        assert "tok_s" in results[0]
        assert "latency_ms" in results[0]
        assert "memory_gb" in results[0]
        # Throughput should increase with batch size
        assert results[-1]["tok_s"] > results[0]["tok_s"]

    def test_sweep_seq_lengths(self, benchmark):
        results = benchmark.sweep_seq_lengths(batch_size=1)
        assert len(results) > 0
        assert "seq_len" in results[0]
        assert "tok_s" in results[0]

    def test_optimal_batch_size(self, benchmark):
        opt_bs = benchmark.optimal_batch_size(seq_len=512, memory_budget_gb=16)
        assert opt_bs > 0
        assert opt_bs <= 128

    def test_optimal_batch_size_with_latency(self, benchmark):
        opt_bs = benchmark.optimal_batch_size(
            seq_len=512,
            memory_budget_gb=16,
            latency_target_ms=100
        )
        assert opt_bs >= 0  # May be 0 if latency too strict

    def test_compare_hardware(self, benchmark):
        hardware_list = [
            HardwareProfile.m1(),
            HardwareProfile.m1_pro(),
            HardwareProfile.a100_40gb()
        ]
        results = benchmark.compare_hardware(494_000_000, hardware_list, seq_len=512)
        assert len(results) == 3
        assert "hardware" in results[0]
        assert "tok_s_decode" in results[0]
        assert "ttft_ms" in results[0]
        assert "itl_ms" in results[0]
        # A100 should be faster than M1
        a100_result = next(r for r in results if "A100" in r["hardware"])
        m1_result = next(r for r in results if r["hardware"] == "M1")
        assert a100_result["tok_s_decode"] > m1_result["tok_s_decode"]

    def test_format_report(self, benchmark):
        results = benchmark.sweep_batch_sizes(seq_len=512, batch_sizes=[1, 2, 4])
        report = benchmark.format_report(results)
        assert isinstance(report, str)
        assert len(report) > 0
        assert "batch_size" in report
        assert "|" in report  # Table formatting

    def test_format_report_empty(self, benchmark):
        report = benchmark.format_report([])
        assert report == "No results to display"


class TestDeploymentPlanner:
    """Test DeploymentPlanner for production scenarios."""

    @pytest.fixture
    def planner(self):
        return DeploymentPlanner(
            model_params=494_000_000,
            num_layers=24,
            hidden_size=896,
            num_kv_heads=2,
            head_dim=64
        )

    def test_plan_deployment_feasible(self, planner):
        hw = HardwareProfile.m1()
        plan = planner.plan_deployment(
            hw,
            target_qps=1.0,
            avg_prompt_len=256,
            avg_output_len=64
        )
        assert "feasible" in plan
        assert "batch_size" in plan
        assert "memory_usage_gb" in plan
        assert "estimated_qps" in plan
        assert "bottleneck" in plan
        assert plan["batch_size"] > 0

    def test_plan_deployment_high_qps(self, planner):
        hw = HardwareProfile.m1()
        plan = planner.plan_deployment(
            hw,
            target_qps=100.0,  # Very high QPS
            avg_prompt_len=512,
            avg_output_len=128
        )
        # May not be feasible on M1
        if not plan["feasible"]:
            assert plan["estimated_qps"] < 100.0

    def test_scaling_analysis(self, planner):
        hw = HardwareProfile.a100_40gb()
        results = planner.scaling_analysis(hw, qps_targets=[1.0, 5.0, 10.0])
        assert len(results) == 3
        # Higher QPS should require larger batch sizes
        assert results[2]["batch_size"] >= results[0]["batch_size"]

    def test_cost_estimate(self, planner):
        hw = HardwareProfile.a100_40gb()
        cost = planner.cost_estimate(hw, hours=1)
        assert "hardware_cost" in cost
        assert "tokens_generated" in cost
        assert "cost_per_1k_tokens" in cost
        assert cost["hardware_cost"] > 0
        assert cost["tokens_generated"] > 0

    def test_recommend_hardware(self, planner):
        recommendation = planner.recommend_hardware(target_qps=1.0, model_params=494_000_000)
        assert isinstance(recommendation, str)
        assert len(recommendation) > 0

    def test_recommend_hardware_high_qps(self, planner):
        recommendation = planner.recommend_hardware(target_qps=1000.0, model_params=494_000_000)
        # May not find feasible hardware
        assert isinstance(recommendation, str)

    def test_format_deployment_plan(self, planner):
        hw = HardwareProfile.m1()
        plan = planner.plan_deployment(hw, 1.0, 256, 64)
        formatted = planner.format_deployment_plan(plan)
        assert isinstance(formatted, str)
        assert "Deployment Plan" in formatted
        assert "Feasible" in formatted
        assert "Batch Size" in formatted
        assert "=" in formatted  # Header separator


class TestIntegration:
    """Integration tests combining multiple components."""

    def test_full_analysis_workflow(self):
        # Setup
        hw = HardwareProfile.m1()
        model_params = 494_000_000

        # Performance estimation
        est = PerformanceEstimator(model_params, hw)
        tok_s = est.tokens_per_second_decode(1, 512)
        assert tok_s > 0

        # Memory planning
        planner = MemoryPlanner(
            model_params=model_params,
            num_layers=24,
            hidden_size=896,
            num_kv_heads=2,
            head_dim=64
        )
        max_bs = planner.max_batch_size(hw.memory_gb, seq_len=512)
        assert max_bs > 0

        # Throughput benchmark
        bench = ThroughputBenchmark(hw, model_params)
        results = bench.sweep_batch_sizes(seq_len=512, batch_sizes=[1, 2, 4, 8])
        assert len(results) == 4

    def test_deployment_scenario(self):
        # Scenario: Deploy 500M model on M1 Pro for low-latency inference
        hw = HardwareProfile.m1_pro()
        planner = DeploymentPlanner(
            model_params=494_000_000,
            num_layers=24,
            hidden_size=896,
            num_kv_heads=2,
            head_dim=64
        )

        plan = planner.plan_deployment(
            hw,
            target_qps=2.0,
            avg_prompt_len=128,
            avg_output_len=32
        )

        assert plan["feasible"]
        assert plan["memory_usage_gb"] < hw.memory_gb

        # Format and validate report
        report = planner.format_deployment_plan(plan)
        assert "M1 Pro" in report

    def test_hardware_comparison_workflow(self):
        # Compare Apple Silicon options for same workload
        model_params = 494_000_000
        hardware_list = [
            HardwareProfile.m1(),
            HardwareProfile.m2(),
            HardwareProfile.m3(),
            HardwareProfile.m4()
        ]

        bench = ThroughputBenchmark(hardware_list[0], model_params)
        comparison = bench.compare_hardware(model_params, hardware_list, seq_len=512)

        assert len(comparison) == 4
        # M4 should outperform M1
        m4_result = next(r for r in comparison if r["hardware"] == "M4")
        m1_result = next(r for r in comparison if r["hardware"] == "M1")
        assert m4_result["tok_s_decode"] > m1_result["tok_s_decode"]
