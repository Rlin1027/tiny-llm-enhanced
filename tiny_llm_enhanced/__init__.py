"""
Tiny-LLM Enhanced - Architecture Analysis, Serving Strategy & Performance Benchmarking
for tiny-llm LLM serving course

Enhanced version of skyzh's tiny-llm
Original: https://github.com/skyzh/tiny-llm

Modules:
    - analysis: Model architecture analysis, attention profiling, serving cost estimation
    - serving: Request scheduling, KV cache management, speculative decoding analysis
    - benchmark: Hardware profiling, performance estimation, deployment planning
"""

__version__ = "1.0.0"

from .analysis import (
    ModelConfig,
    AttentionAnalyzer,
    LayerAnalyzer,
    ServingAnalyzer,
    ArchitectureComparator,
)
from .serving import (
    RequestProfile,
    ScheduleEvent,
    SchedulerSimulator,
    KVCacheManager,
    ChunkedPrefillAnalyzer,
    SpeculativeDecodingAnalyzer,
)
from .benchmark import (
    HardwareProfile,
    PerformanceEstimator,
    MemoryPlanner,
    ThroughputBenchmark,
    DeploymentPlanner,
)
