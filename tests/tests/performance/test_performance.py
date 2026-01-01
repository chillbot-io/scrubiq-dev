"""
Chief Resident - Performance Tests
===================================

Benchmarks for latency, throughput, and resource usage.
These tests ensure the system meets performance requirements.

Targets:
- Redaction (1KB): p50 < 50ms, p95 < 150ms, p99 < 300ms
- Throughput: > 100 texts/sec
- Memory: < 2GB
"""

import gc
import json
import statistics
import time
from pathlib import Path

import pytest


# =============================================================================
# LATENCY BENCHMARKS
# =============================================================================

class TestRedactionLatency:
    """Latency benchmarks for redaction operations."""
    
    @pytest.fixture
    def small_text(self) -> str:
        """~100 byte text."""
        return "Patient John Smith, SSN 123-45-6789, DOB 01/15/1985"
    
    @pytest.fixture
    def medium_text(self) -> str:
        """~1KB text."""
        return """
        PATIENT: John Michael Smith
        DOB: 03/15/1979
        MRN: 12345678
        SSN: 123-45-6789
        
        SUBJECTIVE:
        45-year-old male presents with chest pain for 2 days. Patient reports
        substernal discomfort, non-radiating. No associated shortness of breath,
        diaphoresis, or nausea. Pain is reproducible with palpation.
        
        PMH: Hypertension, Type 2 DM, Hyperlipidemia
        Medications: Lisinopril 10mg daily, Metformin 500mg BID, Atorvastatin 40mg
        Allergies: Penicillin (rash)
        
        Social: Former smoker, quit 5 years ago. Occasional alcohol use.
        Contact: (555) 123-4567, email: jsmith@email.com
        Address: 123 Oak Street, Springfield, IL 62701
        
        OBJECTIVE:
        Vitals: BP 142/88, HR 78, Temp 98.6F, RR 16, SpO2 98% RA
        General: Alert, oriented, no acute distress
        CV: Regular rate and rhythm, no murmurs
        Lungs: Clear bilaterally
        
        ASSESSMENT:
        1. Chest pain - likely musculoskeletal
        2. Hypertension - not at goal
        
        PLAN:
        1. EKG to rule out cardiac etiology
        2. Increase Lisinopril to 20mg
        3. Follow up in 2 weeks
        
        Dr. Jane Wilson, MD
        NPI: 1234567893
        """
    
    @pytest.fixture
    def large_text(self, medium_text) -> str:
        """~10KB text."""
        return medium_text * 10
    
    def test_small_text_latency(self, chief_resident_module, small_text, performance_thresholds):
        """Small text redaction latency."""
        times = []
        
        # Warmup
        for _ in range(5):
            chief_resident_module.redact(small_text)
        
        # Benchmark
        for _ in range(100):
            start = time.perf_counter()
            chief_resident_module.redact(small_text)
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)
        
        p50 = statistics.median(times)
        p95 = sorted(times)[int(len(times) * 0.95)]
        p99 = sorted(times)[int(len(times) * 0.99)]
        
        print(f"\n\nSmall text latency (100B):")
        print(f"  p50: {p50:.2f}ms")
        print(f"  p95: {p95:.2f}ms")
        print(f"  p99: {p99:.2f}ms")
        
        # Small text should be fast
        assert p50 < 50, f"p50 latency {p50:.2f}ms exceeds 50ms"
    
    def test_medium_text_latency(self, chief_resident_module, medium_text, performance_thresholds):
        """1KB text redaction latency."""
        times = []
        
        # Warmup
        for _ in range(3):
            chief_resident_module.redact(medium_text)
        
        # Benchmark
        for _ in range(50):
            start = time.perf_counter()
            chief_resident_module.redact(medium_text)
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)
        
        p50 = statistics.median(times)
        p95 = sorted(times)[int(len(times) * 0.95)]
        p99 = sorted(times)[int(len(times) * 0.99)]
        
        print(f"\n\n1KB text latency:")
        print(f"  p50: {p50:.2f}ms (target: <{performance_thresholds['redaction_1kb_p50_ms']}ms)")
        print(f"  p95: {p95:.2f}ms (target: <{performance_thresholds['redaction_1kb_p95_ms']}ms)")
        print(f"  p99: {p99:.2f}ms (target: <{performance_thresholds['redaction_1kb_p99_ms']}ms)")
        
        assert p50 < performance_thresholds['redaction_1kb_p50_ms'], \
            f"p50 latency {p50:.2f}ms exceeds threshold"
        assert p95 < performance_thresholds['redaction_1kb_p95_ms'], \
            f"p95 latency {p95:.2f}ms exceeds threshold"
        assert p99 < performance_thresholds['redaction_1kb_p99_ms'], \
            f"p99 latency {p99:.2f}ms exceeds threshold"
    
    def test_large_text_latency(self, chief_resident_module, large_text, performance_thresholds):
        """10KB text redaction latency."""
        times = []
        
        # Warmup
        chief_resident_module.redact(large_text)
        
        # Benchmark
        for _ in range(20):
            start = time.perf_counter()
            chief_resident_module.redact(large_text)
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)
        
        p50 = statistics.median(times)
        p99 = sorted(times)[int(len(times) * 0.99)]
        
        print(f"\n\n10KB text latency:")
        print(f"  p50: {p50:.2f}ms")
        print(f"  p99: {p99:.2f}ms (target: <{performance_thresholds['redaction_10kb_p99_ms']}ms)")
        
        assert p99 < performance_thresholds['redaction_10kb_p99_ms'], \
            f"p99 latency {p99:.2f}ms exceeds threshold"


# =============================================================================
# THROUGHPUT BENCHMARKS
# =============================================================================

class TestThroughput:
    """Throughput benchmarks."""
    
    def test_redaction_throughput(self, chief_resident_module, performance_thresholds):
        """Measure texts processed per second."""
        text = "Patient John Smith, SSN 123-45-6789"
        
        # Warmup
        for _ in range(10):
            chief_resident_module.redact(text)
        
        # Benchmark
        count = 0
        start = time.perf_counter()
        duration = 5.0  # 5 seconds
        
        while time.perf_counter() - start < duration:
            chief_resident_module.redact(text)
            count += 1
        
        elapsed = time.perf_counter() - start
        throughput = count / elapsed
        
        print(f"\n\nThroughput:")
        print(f"  {throughput:.0f} texts/sec")
        print(f"  {count} texts in {elapsed:.1f}s")
        print(f"  Target: >{performance_thresholds['throughput_min_per_sec']} texts/sec")
        
        assert throughput >= performance_thresholds['throughput_min_per_sec'], \
            f"Throughput {throughput:.0f}/sec below target"
    
    def test_batch_processing(self, chief_resident_module):
        """Measure batch processing efficiency."""
        texts = [
            f"Patient {i}, SSN {100+i}-45-6789"
            for i in range(100)
        ]
        
        start = time.perf_counter()
        for text in texts:
            chief_resident_module.redact(text)
        elapsed = time.perf_counter() - start
        
        throughput = len(texts) / elapsed
        avg_latency = elapsed / len(texts) * 1000
        
        print(f"\n\nBatch processing (100 texts):")
        print(f"  Total time: {elapsed:.2f}s")
        print(f"  Throughput: {throughput:.0f} texts/sec")
        print(f"  Avg latency: {avg_latency:.2f}ms")


# =============================================================================
# MEMORY BENCHMARKS
# =============================================================================

class TestMemoryUsage:
    """Memory usage benchmarks."""
    
    def test_memory_during_processing(self, chief_resident_module, performance_thresholds):
        """Memory usage during processing stays bounded."""
        try:
            import psutil
        except ImportError:
            pytest.skip("psutil not installed")
        
        import os
        process = psutil.Process(os.getpid())
        
        # Baseline
        gc.collect()
        baseline_mb = process.memory_info().rss / (1024 * 1024)
        
        # Process many texts
        text = "Patient John Smith, SSN 123-45-6789, DOB 01/15/1985"
        for _ in range(1000):
            chief_resident_module.redact(text)
        
        # Check memory
        gc.collect()
        current_mb = process.memory_info().rss / (1024 * 1024)
        growth_mb = current_mb - baseline_mb
        
        print(f"\n\nMemory usage:")
        print(f"  Baseline: {baseline_mb:.0f}MB")
        print(f"  After 1000 redactions: {current_mb:.0f}MB")
        print(f"  Growth: {growth_mb:.0f}MB")
        print(f"  Target: <{performance_thresholds['memory_max_mb']}MB")
        
        assert current_mb < performance_thresholds['memory_max_mb'], \
            f"Memory {current_mb:.0f}MB exceeds limit"
    
    def test_no_memory_leak(self, chief_resident_module):
        """Memory should not grow unbounded with usage."""
        try:
            import psutil
        except ImportError:
            pytest.skip("psutil not installed")
        
        import os
        process = psutil.Process(os.getpid())
        
        text = "Patient John Smith, SSN 123-45-6789"
        memory_readings = []
        
        for i in range(5):
            # Process batch
            for _ in range(200):
                chief_resident_module.redact(text)
            
            gc.collect()
            memory_mb = process.memory_info().rss / (1024 * 1024)
            memory_readings.append(memory_mb)
        
        # Check for trend
        growth_rate = (memory_readings[-1] - memory_readings[0]) / len(memory_readings)
        
        print(f"\n\nMemory trend:")
        for i, mem in enumerate(memory_readings):
            print(f"  Batch {i+1}: {mem:.0f}MB")
        print(f"  Growth rate: {growth_rate:.1f}MB/batch")
        
        # Allow some growth but not excessive
        assert growth_rate < 50, f"Memory growing too fast: {growth_rate:.1f}MB/batch"


# =============================================================================
# DETECTOR BENCHMARKS
# =============================================================================

class TestDetectorPerformance:
    """Performance of individual detectors."""
    
    def test_pattern_detector_latency(self, pattern_detector):
        """Pattern detector is fast."""
        text = "Patient John Smith, SSN 123-45-6789, Phone (555) 123-4567"
        
        times = []
        for _ in range(100):
            start = time.perf_counter()
            pattern_detector.detect(text)
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)
        
        p50 = statistics.median(times)
        p99 = sorted(times)[int(len(times) * 0.99)]
        
        print(f"\n\nPattern detector:")
        print(f"  p50: {p50:.3f}ms")
        print(f"  p99: {p99:.3f}ms")
        
        # Pattern matching should be very fast
        assert p50 < 5, f"Pattern detector p50 {p50:.3f}ms too slow"
    
    def test_checksum_detector_latency(self, checksum_detector):
        """Checksum detector is fast."""
        text = "Card: 4111111111111111, NPI: 1234567893"
        
        times = []
        for _ in range(100):
            start = time.perf_counter()
            checksum_detector.detect(text)
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)
        
        p50 = statistics.median(times)
        
        print(f"\n\nChecksum detector:")
        print(f"  p50: {p50:.3f}ms")
        
        assert p50 < 5, f"Checksum detector p50 {p50:.3f}ms too slow"


# =============================================================================
# SCALING TESTS
# =============================================================================

class TestScaling:
    """Tests for how performance scales with input size."""
    
    def test_linear_scaling(self, chief_resident_module):
        """Performance should scale roughly linearly with input size."""
        base_text = "Patient John Smith, SSN 123-45-6789. "
        
        sizes = [1, 5, 10, 20, 50]
        results = []
        
        for mult in sizes:
            text = base_text * mult
            
            times = []
            for _ in range(10):
                start = time.perf_counter()
                chief_resident_module.redact(text)
                elapsed = (time.perf_counter() - start) * 1000
                times.append(elapsed)
            
            avg = statistics.mean(times)
            results.append((mult, len(text), avg))
        
        print(f"\n\nScaling analysis:")
        print(f"{'Mult':<6} {'Size':<8} {'Latency':<12} {'Per KB':<10}")
        for mult, size, latency in results:
            per_kb = latency / (size / 1024)
            print(f"{mult:<6} {size:<8} {latency:<12.2f} {per_kb:<10.2f}")
        
        # Check that per-KB latency doesn't grow too much
        per_kb_times = [lat / (size / 1024) for _, size, lat in results]
        ratio = per_kb_times[-1] / per_kb_times[0]
        
        # Allow up to 3x slower per KB at larger sizes (due to overhead)
        assert ratio < 3, f"Scaling ratio {ratio:.1f}x too high"
