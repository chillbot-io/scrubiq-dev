#!/usr/bin/env python3
"""
Chief Resident - Soak Test Runner
===================================

Long-running stability test to detect:
- Memory leaks
- Latency degradation
- Resource exhaustion
- Crashes

Usage:
    python tests/soak/soak_runner.py --duration 8    # 8 hours
    python tests/soak/soak_runner.py --duration 24   # 24 hours (overnight)
    python tests/soak/soak_runner.py --duration 0.1  # 6 minutes (quick test)

Output:
    - Real-time metrics every minute
    - Final report saved to tests/reports/soak/
    - Alert on threshold violations
"""

import argparse
import gc
import json
import os
import random
import statistics
import sys
import time
import traceback
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import List, Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class SoakConfig:
    """Soak test configuration."""
    duration_hours: float = 8.0
    report_interval_seconds: float = 60.0
    operations_per_interval: int = 100
    pin: str = "642864"
    
    # Thresholds
    memory_growth_max_mb_per_hour: float = 50.0
    latency_p99_max_ms: float = 500.0
    latency_degradation_max_percent: float = 50.0
    error_rate_max_percent: float = 1.0


@dataclass
class IntervalMetrics:
    """Metrics for a single interval."""
    timestamp: str
    elapsed_hours: float
    operations: int
    errors: int
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    memory_mb: float
    tokens_stored: int


@dataclass
class SoakReport:
    """Final soak test report."""
    start_time: str
    end_time: str
    duration_hours: float
    total_operations: int
    total_errors: int
    error_rate_percent: float
    
    memory_start_mb: float
    memory_end_mb: float
    memory_growth_mb: float
    memory_growth_per_hour: float
    
    latency_start_p99_ms: float
    latency_end_p99_ms: float
    latency_degradation_percent: float
    
    passed: bool
    failures: List[str]
    
    intervals: List[dict]


# =============================================================================
# TEST DATA GENERATION
# =============================================================================

FIRST_NAMES = ["John", "Jane", "Robert", "Mary", "Michael", "Patricia", "William", "Linda"]
LAST_NAMES = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis"]
CITIES = ["Springfield", "Columbus", "Phoenix", "Dallas", "Denver", "Seattle", "Boston"]
STATES = ["IL", "OH", "AZ", "TX", "CO", "WA", "MA"]


def generate_random_text() -> str:
    """Generate random clinical text with PHI."""
    first = random.choice(FIRST_NAMES)
    last = random.choice(LAST_NAMES)
    city = random.choice(CITIES)
    state = random.choice(STATES)
    
    ssn = f"{random.randint(100, 899):03d}-{random.randint(10, 99):02d}-{random.randint(1000, 9999):04d}"
    phone = f"({random.randint(200, 999)}) {random.randint(200, 999)}-{random.randint(1000, 9999):04d}"
    mrn = str(random.randint(10000000, 99999999))
    dob = f"{random.randint(1, 12):02d}/{random.randint(1, 28):02d}/{random.randint(1940, 2000)}"
    zip_code = f"{random.randint(10000, 99999)}"
    
    templates = [
        f"Patient {first} {last} (DOB: {dob}, MRN: {mrn}) presents with chief complaint.",
        f"PATIENT: {first} {last}\nSSN: {ssn}\nPhone: {phone}\nAddress: 123 Main St, {city}, {state} {zip_code}",
        f"Dr. {first} {last} examined the patient. Contact: {phone}",
        f"Discharge summary for {first} {last}, MRN {mrn}. Follow up with Dr. Smith.",
    ]
    
    return random.choice(templates)


def get_memory_mb() -> float:
    """Get current process memory in MB."""
    try:
        import psutil
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 * 1024)
    except ImportError:
        return 0.0


# =============================================================================
# SOAK TEST RUNNER
# =============================================================================

class SoakTestRunner:
    """Runs the soak test."""
    
    def __init__(self, config: SoakConfig):
        self.config = config
        self.cr = None
        self.intervals: List[IntervalMetrics] = []
        self.total_operations = 0
        self.total_errors = 0
        self.start_time = None
        self.memory_start = 0.0
        self.latency_start_p99 = 0.0
    
    def setup(self):
        """Initialize ChiefResident."""
        from chief_resident.core import ChiefResident
        from chief_resident.config import Config
        
        print("Setting up ChiefResident...")
        config = Config()
        self.cr = ChiefResident(config)
        
        print(f"Unlocking with PIN...")
        result = self.cr.unlock(self.config.pin)
        if not result:
            raise RuntimeError("Failed to unlock")
        
        # Wait for models using actual app interface
        print("Waiting for models to load...")
        start_wait = time.time()
        while self.cr.is_models_loading() and (time.time() - start_wait) < 120:
            time.sleep(0.5)
        
        # Also wait for background threads if accessible
        if hasattr(self.cr, '_background_threads'):
            for thread in self.cr._background_threads:
                if thread.is_alive():
                    thread.join(timeout=max(1, 120 - (time.time() - start_wait)))
        
        if not self.cr.is_models_ready():
            raise RuntimeError("Models failed to load")
        
        print("Setup complete!")
    
    def teardown(self):
        """Cleanup."""
        if self.cr:
            try:
                self.cr.lock()
                self.cr.close()
            except Exception:
                pass
    
    def run_interval(self) -> IntervalMetrics:
        """Run operations for one interval and collect metrics."""
        latencies = []
        errors = 0
        
        for _ in range(self.config.operations_per_interval):
            text = generate_random_text()
            
            try:
                start = time.perf_counter()
                result = self.cr.redact(text)
                elapsed = (time.perf_counter() - start) * 1000
                latencies.append(elapsed)
                
                # Occasionally do restore
                if random.random() < 0.3:
                    from chief_resident.types import PrivacyMode
                    self.cr.restore(result.redacted, mode=PrivacyMode.RESEARCH)
                
            except Exception as e:
                errors += 1
                print(f"  Error: {e}")
        
        self.total_operations += len(latencies)
        self.total_errors += errors
        
        # Calculate metrics
        gc.collect()
        memory = get_memory_mb()
        
        elapsed_hours = (time.time() - self.start_time) / 3600
        
        # Get token count using actual app method
        try:
            token_count = self.cr.get_token_count()
        except Exception:
            token_count = 0
        
        return IntervalMetrics(
            timestamp=datetime.now().isoformat(),
            elapsed_hours=round(elapsed_hours, 3),
            operations=len(latencies),
            errors=errors,
            latency_p50_ms=round(statistics.median(latencies), 2) if latencies else 0,
            latency_p95_ms=round(sorted(latencies)[int(len(latencies) * 0.95)], 2) if latencies else 0,
            latency_p99_ms=round(sorted(latencies)[int(len(latencies) * 0.99)], 2) if latencies else 0,
            memory_mb=round(memory, 1),
            tokens_stored=token_count,
        )
    
    def print_interval(self, metrics: IntervalMetrics):
        """Print interval metrics."""
        print(
            f"[{metrics.elapsed_hours:.2f}h] "
            f"ops={metrics.operations} "
            f"err={metrics.errors} "
            f"p50={metrics.latency_p50_ms:.0f}ms "
            f"p99={metrics.latency_p99_ms:.0f}ms "
            f"mem={metrics.memory_mb:.0f}MB "
            f"tokens={metrics.tokens_stored}"
        )
    
    def run(self) -> SoakReport:
        """Run the full soak test."""
        print(f"\n{'='*60}")
        print(f"SOAK TEST - {self.config.duration_hours} hours")
        print(f"{'='*60}\n")
        
        self.setup()
        self.start_time = time.time()
        self.memory_start = get_memory_mb()
        
        # Get initial latency baseline
        initial_metrics = self.run_interval()
        self.latency_start_p99 = initial_metrics.latency_p99_ms
        self.intervals.append(initial_metrics)
        self.print_interval(initial_metrics)
        
        duration_seconds = self.config.duration_hours * 3600
        
        try:
            while time.time() - self.start_time < duration_seconds:
                time.sleep(self.config.report_interval_seconds)
                
                metrics = self.run_interval()
                self.intervals.append(metrics)
                self.print_interval(metrics)
                
                # Check for critical failures
                if metrics.memory_mb > 4000:  # 4GB hard limit
                    print("\n⚠️  CRITICAL: Memory exceeded 4GB, stopping test")
                    break
                
                if metrics.latency_p99_ms > 5000:  # 5 second hard limit
                    print("\n⚠️  CRITICAL: Latency exceeded 5s, stopping test")
                    break
        
        except KeyboardInterrupt:
            print("\n\nTest interrupted by user")
        
        except Exception as e:
            print(f"\n\n⚠️  Test failed with error: {e}")
            traceback.print_exc()
        
        finally:
            self.teardown()
        
        return self.generate_report()
    
    def generate_report(self) -> SoakReport:
        """Generate final report."""
        end_time = time.time()
        duration = (end_time - self.start_time) / 3600
        
        memory_end = self.intervals[-1].memory_mb if self.intervals else 0
        memory_growth = memory_end - self.memory_start
        memory_growth_per_hour = memory_growth / duration if duration > 0 else 0
        
        latency_end_p99 = self.intervals[-1].latency_p99_ms if self.intervals else 0
        latency_degradation = ((latency_end_p99 - self.latency_start_p99) / self.latency_start_p99 * 100
                              if self.latency_start_p99 > 0 else 0)
        
        error_rate = self.total_errors / self.total_operations * 100 if self.total_operations > 0 else 0
        
        # Check for failures
        failures = []
        
        if memory_growth_per_hour > self.config.memory_growth_max_mb_per_hour:
            failures.append(
                f"Memory growth {memory_growth_per_hour:.1f}MB/hr exceeds "
                f"{self.config.memory_growth_max_mb_per_hour}MB/hr"
            )
        
        if latency_end_p99 > self.config.latency_p99_max_ms:
            failures.append(
                f"Latency p99 {latency_end_p99:.0f}ms exceeds {self.config.latency_p99_max_ms}ms"
            )
        
        if latency_degradation > self.config.latency_degradation_max_percent:
            failures.append(
                f"Latency degradation {latency_degradation:.0f}% exceeds "
                f"{self.config.latency_degradation_max_percent}%"
            )
        
        if error_rate > self.config.error_rate_max_percent:
            failures.append(
                f"Error rate {error_rate:.2f}% exceeds {self.config.error_rate_max_percent}%"
            )
        
        return SoakReport(
            start_time=datetime.fromtimestamp(self.start_time).isoformat(),
            end_time=datetime.fromtimestamp(end_time).isoformat(),
            duration_hours=round(duration, 2),
            total_operations=self.total_operations,
            total_errors=self.total_errors,
            error_rate_percent=round(error_rate, 3),
            memory_start_mb=round(self.memory_start, 1),
            memory_end_mb=round(memory_end, 1),
            memory_growth_mb=round(memory_growth, 1),
            memory_growth_per_hour=round(memory_growth_per_hour, 1),
            latency_start_p99_ms=round(self.latency_start_p99, 1),
            latency_end_p99_ms=round(latency_end_p99, 1),
            latency_degradation_percent=round(latency_degradation, 1),
            passed=len(failures) == 0,
            failures=failures,
            intervals=[asdict(i) for i in self.intervals],
        )


def print_report(report: SoakReport):
    """Print report summary."""
    print(f"\n{'='*60}")
    print("SOAK TEST REPORT")
    print(f"{'='*60}\n")
    
    status = "✅ PASSED" if report.passed else "❌ FAILED"
    print(f"Status: {status}\n")
    
    print(f"Duration: {report.duration_hours:.2f} hours")
    print(f"Operations: {report.total_operations:,}")
    print(f"Errors: {report.total_errors} ({report.error_rate_percent:.2f}%)")
    
    print(f"\nMemory:")
    print(f"  Start: {report.memory_start_mb:.0f}MB")
    print(f"  End: {report.memory_end_mb:.0f}MB")
    print(f"  Growth: {report.memory_growth_mb:.0f}MB ({report.memory_growth_per_hour:.1f}MB/hr)")
    
    print(f"\nLatency p99:")
    print(f"  Start: {report.latency_start_p99_ms:.0f}ms")
    print(f"  End: {report.latency_end_p99_ms:.0f}ms")
    print(f"  Degradation: {report.latency_degradation_percent:.0f}%")
    
    if report.failures:
        print(f"\nFailures:")
        for failure in report.failures:
            print(f"  ❌ {failure}")
    
    print()


def save_report(report: SoakReport, output_dir: Path):
    """Save report to file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"soak_report_{timestamp}.json"
    filepath = output_dir / filename
    
    with open(filepath, "w") as f:
        json.dump(asdict(report), f, indent=2)
    
    print(f"Report saved to: {filepath}")


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Chief Resident Soak Test")
    parser.add_argument(
        "--duration", "-d",
        type=float,
        default=8.0,
        help="Test duration in hours (default: 8)"
    )
    parser.add_argument(
        "--interval", "-i",
        type=float,
        default=60.0,
        help="Report interval in seconds (default: 60)"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output directory for reports"
    )
    
    args = parser.parse_args()
    
    config = SoakConfig(
        duration_hours=args.duration,
        report_interval_seconds=args.interval,
    )
    
    runner = SoakTestRunner(config)
    report = runner.run()
    
    print_report(report)
    
    # Save report
    if args.output:
        output_dir = Path(args.output)
    else:
        output_dir = Path(__file__).parent.parent / "reports" / "soak"
    
    save_report(report, output_dir)
    
    # Exit with appropriate code
    sys.exit(0 if report.passed else 1)


if __name__ == "__main__":
    main()
