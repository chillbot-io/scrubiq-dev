#!/usr/bin/env python3
"""
Chief Resident Test Runner
===========================

Run different test suites with a single command.

Test Suites:
  unit          - Direct module tests (no server needed, fast)
  api           - HTTP API tests (requires backend on :8741)
  ui            - Browser UI tests (requires frontend + backend)
  all           - All tests

Usage:
    python run_tests.py              # Show help
    python run_tests.py unit         # Fast unit tests
    python run_tests.py api          # API integration tests
    python run_tests.py ui           # Browser tests (headed)
    python run_tests.py all          # Everything

Subsets:
    python run_tests.py api -k "roundtrip"     # Just roundtrip tests
    python run_tests.py unit -k "checksum"     # Just checksum tests
"""

import subprocess
import sys
import os

# Change to project root
os.chdir(os.path.dirname(os.path.abspath(__file__)))

SUITES = {
    # Unit tests - no server needed
    "unit": {
        "cmd": ["pytest", "tests/test_unit.py", "-v", "--tb=short"],
        "prereqs": ["pytest"],
        "desc": "Direct module tests (fast, no server needed)",
    },
    
    # API tests - need backend running
    "api": {
        "cmd": ["pytest", "tests/test_e2e_hardcore.py", "-v", "--tb=short"],
        "prereqs": ["pytest", "requests", "backend"],
        "desc": "HTTP API tests (requires backend on :8741)",
    },
    
    # UI tests - need frontend + backend
    "ui": {
        "cmd": ["pytest", "tests/test_ui_e2e.py", "-v", "--headed", "--tb=short"],
        "prereqs": ["pytest", "playwright", "backend", "frontend"],
        "desc": "Browser UI tests (requires frontend + backend)",
    },
    "ui-headless": {
        "cmd": ["pytest", "tests/test_ui_e2e.py", "-v", "--tb=short"],
        "prereqs": ["pytest", "playwright", "backend", "frontend"],
        "desc": "Browser UI tests (headless)",
    },
    
    # All tests
    "all": {
        "cmd": ["pytest", "tests/", "-v", "--tb=short"],
        "prereqs": ["pytest", "requests", "backend"],
        "desc": "All tests",
    },
    
    # Specific categories from API tests
    "adversarial": {
        "cmd": ["pytest", "tests/test_e2e_hardcore.py", "-v", "-k", "adversarial", "--tb=short"],
        "prereqs": ["pytest", "requests", "backend"],
        "desc": "Adversarial PHI evasion tests",
    },
    "security": {
        "cmd": ["pytest", "tests/test_e2e_hardcore.py", "-v", "-k", "Security", "--tb=short"],
        "prereqs": ["pytest", "requests", "backend"],
        "desc": "Security control tests",
    },
    "roundtrip": {
        "cmd": ["pytest", "tests/test_e2e_hardcore.py", "-v", "-k", "RoundTrip", "--tb=short"],
        "prereqs": ["pytest", "requests", "backend"],
        "desc": "Redact → restore integrity tests",
    },
    "performance": {
        "cmd": ["pytest", "tests/test_e2e_hardcore.py", "-v", "-k", "Performance", "--tb=short"],
        "prereqs": ["pytest", "requests", "backend"],
        "desc": "Performance and latency tests",
    },
    
    # Quick smoke test
    "quick": {
        "cmd": ["pytest", "tests/test_unit.py", "-v", "-x", "--tb=short", "-k", "basic or empty"],
        "prereqs": ["pytest"],
        "desc": "Quick smoke test (unit tests only)",
    },
}


def print_help():
    print(__doc__)
    print("\nAvailable test suites:")
    print("-" * 60)
    for name, info in SUITES.items():
        desc = info.get("desc", "")
        print(f"  {name:15} {desc}")
    print("-" * 60)
    print("\nExamples:")
    print("  python run_tests.py unit              # Fast module tests")
    print("  python run_tests.py api               # API tests (need backend)")
    print("  python run_tests.py api -k 'ssn'      # Just SSN-related tests")
    print("  python run_tests.py quick             # Quick smoke test")


def check_prereq(prereq: str) -> tuple:
    """Check if a prerequisite is available."""
    if prereq == "pytest":
        try:
            import pytest
            return True, ""
        except ImportError:
            return False, "pytest not installed. Run: pip install pytest"
    
    elif prereq == "requests":
        try:
            import requests
            return True, ""
        except ImportError:
            return False, "requests not installed. Run: pip install requests"
    
    elif prereq == "playwright":
        try:
            from playwright.sync_api import sync_playwright
            return True, ""
        except ImportError:
            return False, "playwright not installed. Run: pip install playwright pytest-playwright && playwright install chromium"
    
    elif prereq == "backend":
        try:
            import requests
            r = requests.get("http://localhost:8741/status", timeout=5)
            if r.status_code == 200:
                return True, ""
            return False, "Backend not healthy. Start with: python -m chief_resident.run_api"
        except:
            return False, "Backend not running on :8741. Start with: python -m chief_resident.run_api"
    
    elif prereq == "frontend":
        try:
            import requests
            r = requests.get("http://localhost:5173", timeout=5)
            return True, ""
        except:
            return False, "Frontend not running on :5173. Start with: cd ui && npm run dev"
    
    return True, ""


def check_prereqs(prereqs: list) -> list:
    """Check all prerequisites, return list of errors."""
    errors = []
    for prereq in prereqs:
        ok, msg = check_prereq(prereq)
        if not ok:
            errors.append(msg)
    return errors


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("--help", "-h", "help"):
        print_help()
        return 0
    
    suite_name = sys.argv[1]
    
    if suite_name not in SUITES:
        print(f"Unknown suite: {suite_name}")
        print(f"Available: {', '.join(SUITES.keys())}")
        return 1
    
    suite = SUITES[suite_name]
    
    # Check prerequisites
    prereqs = suite.get("prereqs", [])
    errors = check_prereqs(prereqs)
    if errors:
        print("Prerequisites not met:")
        for e in errors:
            print(f"  ❌ {e}")
        return 1
    
    # Build command
    cmd = list(suite["cmd"])
    
    # Add any extra args from command line
    if len(sys.argv) > 2:
        cmd.extend(sys.argv[2:])
    
    print(f"Suite: {suite_name}")
    print(f"Desc:  {suite.get('desc', '')}")
    print(f"Cmd:   {' '.join(cmd)}")
    print("=" * 60)
    
    result = subprocess.run(cmd)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
