"""
Serving Strategy & Scheduling Module

Pure-Python serving optimization analysis for LLM inference.
Provides scheduling simulation, KV cache memory analysis, chunked prefill optimization,
and speculative decoding cost-benefit analysis.

All computations use math/dataclasses only - no MLX dependency.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Literal
import math


@dataclass
class RequestProfile:
    """Profile of a single inference request."""

    request_id: str
    prompt_length: int
    max_output_length: int
    priority: float = 1.0
    arrival_time: float = 0.0

    def total_tokens(self) -> int:
        """Total tokens this request will process."""
        return self.prompt_length + self.max_output_length

    def prefill_chunks(self, chunk_size: int = 128) -> int:
        """Number of prefill iterations needed for chunked prefill."""
        return math.ceil(self.prompt_length / chunk_size)


@dataclass
class ScheduleEvent:
    """Single event in a request schedule."""

    request_id: str
    start_time: float
    end_time: float
    event_type: Literal['prefill', 'decode', 'idle']
    tokens_processed: int

    def duration(self) -> float:
        """Event duration."""
        return self.end_time - self.start_time


class SchedulerSimulator:
    """Simulate different request scheduling strategies."""

    def __init__(self, batch_size: int, max_seq_len: int = 512, prefill_chunk_size: int = 128):
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.prefill_chunk_size = prefill_chunk_size
        # Assume 1ms per token for prefill, 2ms per token for decode (simplified)
        self.prefill_time_per_token = 1.0
        self.decode_time_per_token = 2.0

    def fcfs_schedule(self, requests: List[RequestProfile]) -> List[ScheduleEvent]:
        """First-come-first-served scheduling."""
        events = []
        current_time = 0.0

        # Sort by arrival time
        sorted_requests = sorted(requests, key=lambda r: r.arrival_time)

        for req in sorted_requests:
            # Wait for arrival
            current_time = max(current_time, req.arrival_time)

            # Prefill phase
            prefill_time = req.prompt_length * self.prefill_time_per_token
            events.append(ScheduleEvent(
                request_id=req.request_id,
                start_time=current_time,
                end_time=current_time + prefill_time,
                event_type='prefill',
                tokens_processed=req.prompt_length
            ))
            current_time += prefill_time

            # Decode phase
            decode_time = req.max_output_length * self.decode_time_per_token
            events.append(ScheduleEvent(
                request_id=req.request_id,
                start_time=current_time,
                end_time=current_time + decode_time,
                event_type='decode',
                tokens_processed=req.max_output_length
            ))
            current_time += decode_time

        return events

    def sjf_schedule(self, requests: List[RequestProfile]) -> List[ScheduleEvent]:
        """Shortest-job-first scheduling by prompt length."""
        events = []
        current_time = 0.0

        # Sort by prompt length (shortest first), then by arrival time
        sorted_requests = sorted(requests, key=lambda r: (r.prompt_length, r.arrival_time))

        for req in sorted_requests:
            # Wait for arrival
            current_time = max(current_time, req.arrival_time)

            # Prefill phase
            prefill_time = req.prompt_length * self.prefill_time_per_token
            events.append(ScheduleEvent(
                request_id=req.request_id,
                start_time=current_time,
                end_time=current_time + prefill_time,
                event_type='prefill',
                tokens_processed=req.prompt_length
            ))
            current_time += prefill_time

            # Decode phase
            decode_time = req.max_output_length * self.decode_time_per_token
            events.append(ScheduleEvent(
                request_id=req.request_id,
                start_time=current_time,
                end_time=current_time + decode_time,
                event_type='decode',
                tokens_processed=req.max_output_length
            ))
            current_time += decode_time

        return events

    def priority_schedule(self, requests: List[RequestProfile]) -> List[ScheduleEvent]:
        """Priority-based scheduling."""
        events = []
        current_time = 0.0

        # Sort by priority (highest first), then by arrival time
        sorted_requests = sorted(requests, key=lambda r: (-r.priority, r.arrival_time))

        for req in sorted_requests:
            # Wait for arrival
            current_time = max(current_time, req.arrival_time)

            # Prefill phase
            prefill_time = req.prompt_length * self.prefill_time_per_token
            events.append(ScheduleEvent(
                request_id=req.request_id,
                start_time=current_time,
                end_time=current_time + prefill_time,
                event_type='prefill',
                tokens_processed=req.prompt_length
            ))
            current_time += prefill_time

            # Decode phase
            decode_time = req.max_output_length * self.decode_time_per_token
            events.append(ScheduleEvent(
                request_id=req.request_id,
                start_time=current_time,
                end_time=current_time + decode_time,
                event_type='decode',
                tokens_processed=req.max_output_length
            ))
            current_time += decode_time

        return events

    def continuous_batching_schedule(self, requests: List[RequestProfile]) -> List[ScheduleEvent]:
        """Simulate continuous batching: prefill one request while decoding others."""
        events = []

        # Sort by arrival time
        sorted_requests = sorted(requests, key=lambda r: r.arrival_time)

        # Track active decode requests
        active_decodes: List[Tuple[RequestProfile, int, float]] = []  # (req, tokens_left, start_time)
        current_time = 0.0
        request_idx = 0

        while request_idx < len(sorted_requests) or active_decodes:
            # Check if we can start a new request
            if request_idx < len(sorted_requests) and len(active_decodes) < self.batch_size:
                req = sorted_requests[request_idx]
                current_time = max(current_time, req.arrival_time)

                # Prefill (blocks everything)
                prefill_time = req.prompt_length * self.prefill_time_per_token
                events.append(ScheduleEvent(
                    request_id=req.request_id,
                    start_time=current_time,
                    end_time=current_time + prefill_time,
                    event_type='prefill',
                    tokens_processed=req.prompt_length
                ))
                current_time += prefill_time

                # Add to active decodes
                active_decodes.append((req, req.max_output_length, current_time))
                request_idx += 1

            # Decode one token for all active requests
            if active_decodes:
                decode_time = self.decode_time_per_token
                for i, (req, tokens_left, start_time) in enumerate(active_decodes):
                    active_decodes[i] = (req, tokens_left - 1, start_time)

                current_time += decode_time

                # Remove completed requests and record events
                new_active = []
                for req, tokens_left, start_time in active_decodes:
                    if tokens_left <= 0:
                        events.append(ScheduleEvent(
                            request_id=req.request_id,
                            start_time=start_time,
                            end_time=current_time,
                            event_type='decode',
                            tokens_processed=req.max_output_length
                        ))
                    else:
                        new_active.append((req, tokens_left, start_time))
                active_decodes = new_active

            # Prevent infinite loop if no requests to process
            if request_idx >= len(sorted_requests) and not active_decodes:
                break

        return events

    def compare_schedules(self, requests: List[RequestProfile]) -> Dict[str, Dict[str, float]]:
        """Compare all scheduling strategies."""
        strategies = {
            'fcfs': self.fcfs_schedule(requests),
            'sjf': self.sjf_schedule(requests),
            'priority': self.priority_schedule(requests),
            'continuous_batching': self.continuous_batching_schedule(requests)
        }

        results = {}
        for name, events in strategies.items():
            # Calculate metrics
            latencies = {}
            for event in events:
                if event.request_id not in latencies:
                    latencies[event.request_id] = {'start': event.start_time, 'end': event.end_time}
                else:
                    latencies[event.request_id]['end'] = max(
                        latencies[event.request_id]['end'], event.end_time
                    )

            request_latencies = []
            for req in requests:
                if req.request_id in latencies:
                    lat = latencies[req.request_id]['end'] - req.arrival_time
                    request_latencies.append(lat)

            avg_latency = sum(request_latencies) / len(request_latencies) if request_latencies else 0
            p99_latency = sorted(request_latencies)[int(len(request_latencies) * 0.99)] if request_latencies else 0

            total_time = max((e.end_time for e in events), default=0)
            total_tokens = sum(req.total_tokens() for req in requests)
            throughput = total_tokens / total_time if total_time > 0 else 0

            results[name] = {
                'avg_latency': avg_latency,
                'p99_latency': p99_latency,
                'throughput': throughput
            }

        return results


class KVCacheManager:
    """Manage KV cache memory and slot allocation."""

    def __init__(
        self,
        max_slots: int,
        max_seq_len: int,
        hidden_size: int,
        num_kv_heads: int,
        head_dim: int,
        num_layers: int,
        dtype_bytes: int = 2
    ):
        self.max_slots = max_slots
        self.max_seq_len = max_seq_len
        self.hidden_size = hidden_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.num_layers = num_layers
        self.dtype_bytes = dtype_bytes

    def memory_per_slot(self) -> int:
        """Bytes for one slot at max_seq_len."""
        # K and V tensors per layer: [max_seq_len, num_kv_heads, head_dim]
        kv_size_per_layer = 2 * self.max_seq_len * self.num_kv_heads * self.head_dim
        total_size = kv_size_per_layer * self.num_layers * self.dtype_bytes
        return total_size

    def total_memory(self) -> int:
        """Total bytes for all slots."""
        return self.max_slots * self.memory_per_slot()

    def slot_utilization(self, active_requests: List[Dict]) -> Dict[str, float]:
        """
        Calculate slot utilization metrics.

        active_requests: list of dicts with 'request_id', 'current_length'
        """
        used_slots = len(active_requests)
        used_bytes = sum(
            req['current_length'] * self.num_kv_heads * self.head_dim * 2 * self.num_layers * self.dtype_bytes
            for req in active_requests
        )
        allocated_bytes = used_slots * self.memory_per_slot()
        wasted_bytes = allocated_bytes - used_bytes
        fragmentation_ratio = wasted_bytes / allocated_bytes if allocated_bytes > 0 else 0

        return {
            'used_slots': used_slots,
            'wasted_bytes': wasted_bytes,
            'fragmentation_ratio': fragmentation_ratio
        }

    def eviction_candidates(
        self,
        active_requests: List[Dict],
        strategy: Literal['lru', 'fifo', 'shortest'] = 'lru'
    ) -> List[str]:
        """
        Return sorted list of request_ids to evict.

        active_requests: list of dicts with 'request_id', 'last_access_time', 'arrival_time', 'current_length'
        """
        if strategy == 'lru':
            # Least recently used
            sorted_requests = sorted(active_requests, key=lambda r: r.get('last_access_time', 0))
        elif strategy == 'fifo':
            # First in, first out
            sorted_requests = sorted(active_requests, key=lambda r: r.get('arrival_time', 0))
        elif strategy == 'shortest':
            # Shortest sequence
            sorted_requests = sorted(active_requests, key=lambda r: r.get('current_length', 0))
        else:
            sorted_requests = active_requests

        return [req['request_id'] for req in sorted_requests]

    def optimal_slot_count(self, memory_budget_gb: float) -> int:
        """Maximum slots that fit in memory budget."""
        memory_budget_bytes = memory_budget_gb * (1024 ** 3)
        return int(memory_budget_bytes / self.memory_per_slot())

    def memory_timeline(self, requests: List[RequestProfile]) -> List[Tuple[float, int]]:
        """
        Simulate memory usage over time.

        Returns list of (time, memory_bytes) tuples.
        """
        timeline = []
        events = []

        # Create events for request start and end
        for req in requests:
            events.append(('start', req.arrival_time, req.request_id, req.prompt_length))
            # Assume request completes after total_tokens * 1.5ms (simplified)
            completion_time = req.arrival_time + req.total_tokens() * 1.5
            events.append(('end', completion_time, req.request_id, 0))

        # Sort by time
        events.sort(key=lambda e: e[1])

        active = {}
        for event_type, time, request_id, length in events:
            if event_type == 'start':
                active[request_id] = length
            else:
                active.pop(request_id, None)

            # Calculate current memory
            current_memory = sum(
                seq_len * self.num_kv_heads * self.head_dim * 2 * self.num_layers * self.dtype_bytes
                for seq_len in active.values()
            )
            timeline.append((time, current_memory))

        return timeline


class ChunkedPrefillAnalyzer:
    """Analyze chunked prefill strategies."""

    def __init__(self, chunk_sizes: List[int]):
        self.chunk_sizes = chunk_sizes
        # Simplified timing model: prefill is 1ms/token, decode is 2ms/token
        self.prefill_time_per_token = 1.0
        self.decode_time_per_token = 2.0

    def analyze_chunk_size(self, prompt_length: int, chunk_size: int) -> Dict[str, float]:
        """Analyze performance for a given chunk size."""
        num_chunks = math.ceil(prompt_length / chunk_size)

        # Each chunk takes chunk_size * prefill_time
        prefill_time_ms = num_chunks * chunk_size * self.prefill_time_per_token

        # Decode can start after first chunk, but we wait for all chunks
        # Decode delay is the time before first decode token
        decode_delay_ms = chunk_size * self.prefill_time_per_token

        return {
            'num_chunks': num_chunks,
            'decode_delay_ms': decode_delay_ms,
            'prefill_time_ms': prefill_time_ms
        }

    def optimal_chunk_size(self, prompt_length: int, target_decode_latency_ms: float = 50) -> int:
        """Find optimal chunk size for target decode latency."""
        best_chunk = self.chunk_sizes[0]
        best_score = float('inf')

        for chunk_size in self.chunk_sizes:
            analysis = self.analyze_chunk_size(prompt_length, chunk_size)

            # Score based on how close to target and total prefill time
            decode_delay_diff = abs(analysis['decode_delay_ms'] - target_decode_latency_ms)
            score = decode_delay_diff + analysis['prefill_time_ms'] * 0.01

            if score < best_score:
                best_score = score
                best_chunk = chunk_size

        return best_chunk

    def pipeline_efficiency(self, requests: List[RequestProfile], chunk_size: int) -> float:
        """
        Calculate how well prefill and decode can overlap.

        Returns efficiency ratio (0-1, higher is better).
        """
        total_prefill_time = 0.0
        total_decode_time = 0.0
        total_overlap_time = 0.0

        for req in requests:
            num_chunks = math.ceil(req.prompt_length / chunk_size)
            prefill_time = num_chunks * chunk_size * self.prefill_time_per_token
            decode_time = req.max_output_length * self.decode_time_per_token

            # Overlap is when decode can start before prefill finishes
            # With chunking, decode can start after first chunk
            first_chunk_time = min(chunk_size, req.prompt_length) * self.prefill_time_per_token
            overlap = max(0, prefill_time - first_chunk_time)

            total_prefill_time += prefill_time
            total_decode_time += decode_time
            total_overlap_time += min(overlap, decode_time)

        total_time = total_prefill_time + total_decode_time
        potential_overlap = min(total_prefill_time, total_decode_time)

        efficiency = total_overlap_time / potential_overlap if potential_overlap > 0 else 0
        return efficiency

    def format_analysis(self, prompt_lengths: List[int]) -> str:
        """Create ASCII table showing chunk size impact."""
        lines = []
        lines.append("Chunk Size Analysis")
        lines.append("=" * 70)
        lines.append(f"{'Chunk':>8} | {'Prompt':>8} | {'Chunks':>8} | {'Delay(ms)':>10} | {'Prefill(ms)':>12}")
        lines.append("-" * 70)

        for chunk_size in self.chunk_sizes:
            for prompt_len in prompt_lengths:
                analysis = self.analyze_chunk_size(prompt_len, chunk_size)
                lines.append(
                    f"{chunk_size:8d} | {prompt_len:8d} | {analysis['num_chunks']:8.0f} | "
                    f"{analysis['decode_delay_ms']:10.1f} | {analysis['prefill_time_ms']:12.1f}"
                )

        return "\n".join(lines)


class SpeculativeDecodingAnalyzer:
    """Analyze speculative decoding cost-benefit."""

    def __init__(self, target_params: int, draft_params: int, num_drafts: int = 4):
        self.target_params = target_params
        self.draft_params = draft_params
        self.num_drafts = num_drafts

        # Simplified compute model: time proportional to params
        self.target_time_per_token = 10.0
        self.draft_time_per_token = self.target_time_per_token * (draft_params / target_params)

    def acceptance_rate_impact(self, accept_rates: List[float]) -> List[Dict[str, float]]:
        """Calculate impact of different acceptance rates."""
        results = []

        for accept_rate in accept_rates:
            # Expected tokens per speculative step
            expected_accepted = self.num_drafts * accept_rate
            tokens_per_step = 1 + expected_accepted  # 1 from target verification + accepted drafts

            # Time for one speculative step
            draft_time = self.num_drafts * self.draft_time_per_token
            verify_time = self.target_time_per_token
            total_time = draft_time + verify_time

            # Time for baseline (no speculation)
            baseline_time = tokens_per_step * self.target_time_per_token

            # Speedup
            speedup = baseline_time / total_time

            # Wasted compute (drafts that got rejected)
            rejected_drafts = self.num_drafts * (1 - accept_rate)
            wasted_compute = rejected_drafts * self.draft_time_per_token

            results.append({
                'accept_rate': accept_rate,
                'speedup': speedup,
                'wasted_compute': wasted_compute
            })

        return results

    def optimal_num_drafts(self, accept_rate: float) -> int:
        """Find optimal number of draft tokens for given acceptance rate."""
        best_num = 1
        best_speedup = 0.0

        for num_drafts in range(1, 11):
            expected_accepted = num_drafts * accept_rate
            tokens_per_step = 1 + expected_accepted

            draft_time = num_drafts * self.draft_time_per_token
            verify_time = self.target_time_per_token
            total_time = draft_time + verify_time

            baseline_time = tokens_per_step * self.target_time_per_token
            speedup = baseline_time / total_time

            if speedup > best_speedup:
                best_speedup = speedup
                best_num = num_drafts

        return best_num

    def draft_model_requirements(self, target_speedup: float) -> Dict[str, float]:
        """Calculate constraints on draft model for target speedup."""
        # For a given speedup, what's the max draft model size?
        # speedup = baseline / (draft_time + verify_time)
        # draft_time = num_drafts * draft_time_per_token
        # Assume 50% acceptance rate as baseline

        accept_rate = 0.5
        expected_accepted = self.num_drafts * accept_rate
        tokens_per_step = 1 + expected_accepted
        baseline_time = tokens_per_step * self.target_time_per_token

        # total_time = baseline_time / speedup
        total_time = baseline_time / target_speedup
        verify_time = self.target_time_per_token
        draft_time = total_time - verify_time

        # draft_time = num_drafts * draft_time_per_token
        max_draft_time_per_token = draft_time / self.num_drafts

        # draft_time_per_token = target_time_per_token * (draft_params / target_params)
        max_draft_params = (max_draft_time_per_token / self.target_time_per_token) * self.target_params

        return {
            'max_draft_params': max_draft_params,
            'max_param_ratio': max_draft_params / self.target_params,
            'required_accept_rate': accept_rate
        }

    def cost_benefit(self, accept_rate: float, num_drafts: int) -> Dict[str, float]:
        """Comprehensive cost-benefit analysis."""
        expected_accepted = num_drafts * accept_rate
        tokens_per_step = 1 + expected_accepted

        draft_time = num_drafts * self.draft_time_per_token
        verify_time = self.target_time_per_token
        total_time = draft_time + verify_time

        baseline_time = tokens_per_step * self.target_time_per_token
        speedup = baseline_time / total_time

        # Compute overhead
        draft_compute = num_drafts * self.draft_time_per_token
        target_compute = self.target_time_per_token
        compute_overhead = draft_compute / target_compute

        # Net speedup (accounting for overhead)
        net_speedup = speedup if speedup > 1.0 else 1.0

        return {
            'tokens_per_step': tokens_per_step,
            'compute_overhead': compute_overhead,
            'net_speedup': net_speedup
        }
