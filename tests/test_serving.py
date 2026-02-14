"""Tests for serving.py module."""

import sys
sys.path.insert(0, '.')

import pytest
from tiny_llm_enhanced.serving import (
    RequestProfile,
    ScheduleEvent,
    SchedulerSimulator,
    KVCacheManager,
    ChunkedPrefillAnalyzer,
    SpeculativeDecodingAnalyzer
)


class TestRequestProfile:
    """Test RequestProfile dataclass."""

    def test_total_tokens(self):
        req = RequestProfile('r1', prompt_length=100, max_output_length=50)
        assert req.total_tokens() == 150

    def test_prefill_chunks_exact(self):
        req = RequestProfile('r1', prompt_length=256, max_output_length=50)
        assert req.prefill_chunks(chunk_size=128) == 2

    def test_prefill_chunks_partial(self):
        req = RequestProfile('r1', prompt_length=300, max_output_length=50)
        assert req.prefill_chunks(chunk_size=128) == 3

    def test_priority_default(self):
        req = RequestProfile('r1', prompt_length=100, max_output_length=50)
        assert req.priority == 1.0

    def test_arrival_time_default(self):
        req = RequestProfile('r1', prompt_length=100, max_output_length=50)
        assert req.arrival_time == 0.0


class TestScheduleEvent:
    """Test ScheduleEvent dataclass."""

    def test_duration(self):
        event = ScheduleEvent('r1', start_time=0.0, end_time=10.0, event_type='prefill', tokens_processed=100)
        assert event.duration() == 10.0

    def test_event_type_prefill(self):
        event = ScheduleEvent('r1', start_time=0.0, end_time=5.0, event_type='prefill', tokens_processed=50)
        assert event.event_type == 'prefill'

    def test_event_type_decode(self):
        event = ScheduleEvent('r1', start_time=5.0, end_time=15.0, event_type='decode', tokens_processed=50)
        assert event.event_type == 'decode'


class TestSchedulerSimulator:
    """Test SchedulerSimulator."""

    def test_fcfs_schedule_single_request(self):
        scheduler = SchedulerSimulator(batch_size=4)
        requests = [RequestProfile('r1', prompt_length=100, max_output_length=50, arrival_time=0.0)]
        events = scheduler.fcfs_schedule(requests)

        assert len(events) == 2  # prefill + decode
        assert events[0].event_type == 'prefill'
        assert events[1].event_type == 'decode'
        assert events[0].tokens_processed == 100
        assert events[1].tokens_processed == 50

    def test_fcfs_schedule_multiple_requests(self):
        scheduler = SchedulerSimulator(batch_size=4)
        requests = [
            RequestProfile('r1', prompt_length=100, max_output_length=50, arrival_time=0.0),
            RequestProfile('r2', prompt_length=200, max_output_length=100, arrival_time=0.0)
        ]
        events = scheduler.fcfs_schedule(requests)

        assert len(events) == 4  # 2 requests * 2 events each
        assert events[0].request_id == 'r1'
        assert events[2].request_id == 'r2'

    def test_fcfs_respects_arrival_time(self):
        scheduler = SchedulerSimulator(batch_size=4)
        requests = [
            RequestProfile('r1', prompt_length=100, max_output_length=50, arrival_time=10.0),
            RequestProfile('r2', prompt_length=100, max_output_length=50, arrival_time=0.0)
        ]
        events = scheduler.fcfs_schedule(requests)

        # r2 should be processed first (earlier arrival)
        assert events[0].request_id == 'r2'
        assert events[2].request_id == 'r1'

    def test_sjf_schedule_shortest_first(self):
        scheduler = SchedulerSimulator(batch_size=4)
        requests = [
            RequestProfile('r1', prompt_length=200, max_output_length=50, arrival_time=0.0),
            RequestProfile('r2', prompt_length=100, max_output_length=50, arrival_time=0.0)
        ]
        events = scheduler.sjf_schedule(requests)

        # r2 has shorter prompt, should be first
        assert events[0].request_id == 'r2'
        assert events[2].request_id == 'r1'

    def test_priority_schedule_high_priority_first(self):
        scheduler = SchedulerSimulator(batch_size=4)
        requests = [
            RequestProfile('r1', prompt_length=100, max_output_length=50, priority=1.0, arrival_time=0.0),
            RequestProfile('r2', prompt_length=100, max_output_length=50, priority=2.0, arrival_time=0.0)
        ]
        events = scheduler.priority_schedule(requests)

        # r2 has higher priority, should be first
        assert events[0].request_id == 'r2'
        assert events[2].request_id == 'r1'

    def test_continuous_batching_schedule(self):
        scheduler = SchedulerSimulator(batch_size=2)
        requests = [
            RequestProfile('r1', prompt_length=100, max_output_length=50, arrival_time=0.0),
            RequestProfile('r2', prompt_length=100, max_output_length=50, arrival_time=0.0)
        ]
        events = scheduler.continuous_batching_schedule(requests)

        # Should have prefill events and decode events
        prefill_events = [e for e in events if e.event_type == 'prefill']
        decode_events = [e for e in events if e.event_type == 'decode']

        assert len(prefill_events) == 2
        assert len(decode_events) == 2

    def test_compare_schedules(self):
        scheduler = SchedulerSimulator(batch_size=4)
        requests = [
            RequestProfile('r1', prompt_length=100, max_output_length=50, arrival_time=0.0),
            RequestProfile('r2', prompt_length=200, max_output_length=100, arrival_time=0.0)
        ]
        results = scheduler.compare_schedules(requests)

        assert 'fcfs' in results
        assert 'sjf' in results
        assert 'priority' in results
        assert 'continuous_batching' in results

        # Each result should have metrics
        for strategy, metrics in results.items():
            assert 'avg_latency' in metrics
            assert 'p99_latency' in metrics
            assert 'throughput' in metrics
            assert metrics['throughput'] > 0


class TestKVCacheManager:
    """Test KVCacheManager."""

    def test_memory_per_slot(self):
        manager = KVCacheManager(
            max_slots=8,
            max_seq_len=512,
            hidden_size=1024,
            num_kv_heads=8,
            head_dim=64,
            num_layers=12,
            dtype_bytes=2
        )
        mem = manager.memory_per_slot()
        # K and V per layer: 2 * 512 * 8 * 64 = 524288
        # Total: 524288 * 12 * 2 = 12582912
        assert mem == 12582912

    def test_total_memory(self):
        manager = KVCacheManager(
            max_slots=8,
            max_seq_len=512,
            hidden_size=1024,
            num_kv_heads=8,
            head_dim=64,
            num_layers=12,
            dtype_bytes=2
        )
        total = manager.total_memory()
        expected = manager.memory_per_slot() * 8
        assert total == expected

    def test_slot_utilization_empty(self):
        manager = KVCacheManager(
            max_slots=8,
            max_seq_len=512,
            hidden_size=1024,
            num_kv_heads=8,
            head_dim=64,
            num_layers=12
        )
        result = manager.slot_utilization([])
        assert result['used_slots'] == 0
        assert result['wasted_bytes'] == 0

    def test_slot_utilization_partial(self):
        manager = KVCacheManager(
            max_slots=8,
            max_seq_len=512,
            hidden_size=1024,
            num_kv_heads=8,
            head_dim=64,
            num_layers=12
        )
        active = [
            {'request_id': 'r1', 'current_length': 100},
            {'request_id': 'r2', 'current_length': 200}
        ]
        result = manager.slot_utilization(active)
        assert result['used_slots'] == 2
        assert result['wasted_bytes'] > 0
        assert 0 <= result['fragmentation_ratio'] <= 1

    def test_eviction_candidates_lru(self):
        manager = KVCacheManager(max_slots=8, max_seq_len=512, hidden_size=1024, num_kv_heads=8, head_dim=64, num_layers=12)
        active = [
            {'request_id': 'r1', 'last_access_time': 10.0, 'arrival_time': 0.0, 'current_length': 100},
            {'request_id': 'r2', 'last_access_time': 5.0, 'arrival_time': 0.0, 'current_length': 100}
        ]
        candidates = manager.eviction_candidates(active, strategy='lru')
        assert candidates == ['r2', 'r1']  # r2 accessed earlier

    def test_eviction_candidates_fifo(self):
        manager = KVCacheManager(max_slots=8, max_seq_len=512, hidden_size=1024, num_kv_heads=8, head_dim=64, num_layers=12)
        active = [
            {'request_id': 'r1', 'last_access_time': 10.0, 'arrival_time': 5.0, 'current_length': 100},
            {'request_id': 'r2', 'last_access_time': 5.0, 'arrival_time': 0.0, 'current_length': 100}
        ]
        candidates = manager.eviction_candidates(active, strategy='fifo')
        assert candidates == ['r2', 'r1']  # r2 arrived first

    def test_eviction_candidates_shortest(self):
        manager = KVCacheManager(max_slots=8, max_seq_len=512, hidden_size=1024, num_kv_heads=8, head_dim=64, num_layers=12)
        active = [
            {'request_id': 'r1', 'last_access_time': 10.0, 'arrival_time': 0.0, 'current_length': 200},
            {'request_id': 'r2', 'last_access_time': 5.0, 'arrival_time': 0.0, 'current_length': 100}
        ]
        candidates = manager.eviction_candidates(active, strategy='shortest')
        assert candidates == ['r2', 'r1']  # r2 is shorter

    def test_optimal_slot_count(self):
        manager = KVCacheManager(
            max_slots=8,
            max_seq_len=512,
            hidden_size=1024,
            num_kv_heads=8,
            head_dim=64,
            num_layers=12
        )
        optimal = manager.optimal_slot_count(memory_budget_gb=1.0)
        assert optimal > 0
        assert optimal * manager.memory_per_slot() <= 1.0 * (1024 ** 3)

    def test_memory_timeline_empty(self):
        manager = KVCacheManager(max_slots=8, max_seq_len=512, hidden_size=1024, num_kv_heads=8, head_dim=64, num_layers=12)
        timeline = manager.memory_timeline([])
        assert timeline == []

    def test_memory_timeline_single_request(self):
        manager = KVCacheManager(max_slots=8, max_seq_len=512, hidden_size=1024, num_kv_heads=8, head_dim=64, num_layers=12)
        requests = [RequestProfile('r1', prompt_length=100, max_output_length=50, arrival_time=0.0)]
        timeline = manager.memory_timeline(requests)

        assert len(timeline) > 0
        # Memory should go up then down
        assert timeline[0][1] > 0  # Memory used when request starts


class TestChunkedPrefillAnalyzer:
    """Test ChunkedPrefillAnalyzer."""

    def test_analyze_chunk_size_exact(self):
        analyzer = ChunkedPrefillAnalyzer([64, 128, 256])
        result = analyzer.analyze_chunk_size(prompt_length=256, chunk_size=128)

        assert result['num_chunks'] == 2
        assert result['decode_delay_ms'] == 128.0  # chunk_size * 1.0 ms/token
        assert result['prefill_time_ms'] == 256.0  # 2 chunks * 128 * 1.0

    def test_analyze_chunk_size_partial(self):
        analyzer = ChunkedPrefillAnalyzer([64, 128, 256])
        result = analyzer.analyze_chunk_size(prompt_length=300, chunk_size=128)

        assert result['num_chunks'] == 3  # ceil(300/128)

    def test_optimal_chunk_size(self):
        analyzer = ChunkedPrefillAnalyzer([64, 128, 256])
        optimal = analyzer.optimal_chunk_size(prompt_length=256, target_decode_latency_ms=50)

        assert optimal in [64, 128, 256]
        # Smaller chunks should be preferred for lower decode latency
        assert optimal == 64

    def test_pipeline_efficiency(self):
        analyzer = ChunkedPrefillAnalyzer([64, 128, 256])
        requests = [
            RequestProfile('r1', prompt_length=256, max_output_length=100),
            RequestProfile('r2', prompt_length=128, max_output_length=50)
        ]
        efficiency = analyzer.pipeline_efficiency(requests, chunk_size=128)

        assert 0 <= efficiency <= 1

    def test_format_analysis(self):
        analyzer = ChunkedPrefillAnalyzer([64, 128])
        output = analyzer.format_analysis([128, 256])

        assert 'Chunk Size Analysis' in output
        assert '64' in output
        assert '128' in output


class TestSpeculativeDecodingAnalyzer:
    """Test SpeculativeDecodingAnalyzer."""

    def test_acceptance_rate_impact_single(self):
        analyzer = SpeculativeDecodingAnalyzer(target_params=7_000_000_000, draft_params=500_000_000, num_drafts=4)
        results = analyzer.acceptance_rate_impact([0.5])

        assert len(results) == 1
        assert results[0]['accept_rate'] == 0.5
        assert results[0]['speedup'] > 0
        assert results[0]['wasted_compute'] >= 0

    def test_acceptance_rate_impact_multiple(self):
        analyzer = SpeculativeDecodingAnalyzer(target_params=7_000_000_000, draft_params=500_000_000, num_drafts=4)
        results = analyzer.acceptance_rate_impact([0.3, 0.5, 0.7])

        assert len(results) == 3
        # Higher acceptance rate should give better speedup
        assert results[2]['speedup'] > results[0]['speedup']

    def test_optimal_num_drafts_low_acceptance(self):
        analyzer = SpeculativeDecodingAnalyzer(target_params=7_000_000_000, draft_params=500_000_000)
        optimal = analyzer.optimal_num_drafts(accept_rate=0.3)

        assert optimal >= 1
        assert optimal <= 10

    def test_optimal_num_drafts_high_acceptance(self):
        analyzer = SpeculativeDecodingAnalyzer(target_params=7_000_000_000, draft_params=500_000_000)
        optimal = analyzer.optimal_num_drafts(accept_rate=0.8)

        assert optimal >= 1
        assert optimal <= 10
        # Higher acceptance should allow more drafts
        optimal_low = analyzer.optimal_num_drafts(accept_rate=0.3)
        assert optimal >= optimal_low

    def test_draft_model_requirements(self):
        analyzer = SpeculativeDecodingAnalyzer(target_params=7_000_000_000, draft_params=500_000_000, num_drafts=4)
        requirements = analyzer.draft_model_requirements(target_speedup=2.0)

        assert 'max_draft_params' in requirements
        assert 'max_param_ratio' in requirements
        assert 'required_accept_rate' in requirements
        assert requirements['max_draft_params'] > 0
        assert requirements['max_param_ratio'] > 0

    def test_cost_benefit_positive_speedup(self):
        analyzer = SpeculativeDecodingAnalyzer(target_params=7_000_000_000, draft_params=500_000_000, num_drafts=4)
        result = analyzer.cost_benefit(accept_rate=0.6, num_drafts=4)

        assert result['tokens_per_step'] > 1
        assert result['compute_overhead'] > 0
        assert result['net_speedup'] >= 1.0

    def test_cost_benefit_low_acceptance(self):
        analyzer = SpeculativeDecodingAnalyzer(target_params=7_000_000_000, draft_params=500_000_000, num_drafts=4)
        result = analyzer.cost_benefit(accept_rate=0.2, num_drafts=4)

        # Low acceptance should reduce tokens per step
        assert result['tokens_per_step'] < 3  # 1 + 4*0.2 = 1.8


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
