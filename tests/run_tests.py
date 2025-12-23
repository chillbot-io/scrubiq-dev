#!/usr/bin/env python3
"""
Chief Resident Test Runner
===========================

Easy way to run different test suites.

Usage:
    python run_tests.py              # Run all tests
    python run_tests.py api          # Run API tests only
    python run_tests.py ui           # Run UI tests only
    python run_tests.py adversarial  # Run adversarial tests only
    python run_tests.py quick        # Run quick smoke test
    python run_tests.py --help       # Show help
"""

import subprocess
import sys
import os

# Change to project root
os.chdir(os.path.dirname(os.path.abspath(__file__)))

SUITES = {
    "all": [
        "pytest", "tests/", "-v", "--tb=short"
    ],
    "api": [
        "pytest", "tests/test_e2e_hardcore.py", "-v", "--tb=short"
    ],
    "ui": [
        "pytest", "tests/test_ui_e2e.py", "-v", "--headed", "--tb=short"
    ],
    "ui-headless": [
        "pytest", "tests/test_ui_e2e.py", "-v", "--tb=short"
    ],
    "adversarial": [
        "pytest", "tests/test_e2e_hardcore.py", "-v", "-k", "adversarial", "--tb=short"
    ],
    "phi-leak": [
        "pytest", "tests/test_e2e_hardcore.py", "-v", "-k", "PHILeak", "--tb=short"
    ],
    "security": [
        "pytest", "tests/test_e2e_hardcore.py", "-v", "-k", "Security", "--tb=short"
    ],
    "roundtrip": [
        "pytest", "tests/test_e2e_hardcore.py", "-v", "-k", "RoundTrip", "--tb=short"
    ],
    "quick": [
        "pytest", "tests/test_e2e_hardcore.py", "-v", "-x", "--tb=short",
        "-k", "test_basic_roundtrip or test_empty_input or test_clinical_note"
    ],
    "redact": [
        "pytest", "tests/test_e2e_hardcore.py", "-v", "--tb=short",
        "-k", "test_basic_roundtrip or test_empty_input or test_whitespace or test_very_long or test_no_partial"
    ],
    "performance": [
        "pytest", "tests/test_e2e_hardcore.py", "-v", "-k", "Performance", "--tb=short"
    ],
}

def print_help():
    print(__doc__)
    print("\nAvailable suites:")
    for name, cmd in SUITES.items():
        desc = " ".join(cmd[2:6]) if len(cmd) > 2 else ""
        print(f"  {name:15} - {desc}")
    print("\nExamples:")
    print("  python run_tests.py api          # Test API endpoints")
    print("  python run_tests.py ui           # Test UI with visible browser")
    print("  python run_tests.py adversarial  # Test evasion techniques")
    print("  python run_tests.py quick        # Quick smoke test")

def check_prereqs():
    """Check that prerequisites are installed."""
    errors = []
    
    # Check pytest
    try:
        import pytest
    except ImportError:
        errors.append("pytest not installed. Run: pip install pytest")
    
    # Check requests
    try:
        import requests
    except ImportError:
        errors.append("requests not installed. Run: pip install requests")
    
    # Check backend is running
    try:
        import requests
        r = requests.get("http://localhost:8741/status", timeout=5)
        if r.status_code != 200:
            errors.append("Backend not healthy. Start with: python -m chief_resident.run_api")
    except:
        errors.append("Backend not running. Start with: python -m chief_resident.run_api")
    
    return errors

def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("--help", "-h"):
        print_help()
        return 0
    
    suite = sys.argv[1]
    
    if suite not in SUITES:
        print(f"Unknown suite: {suite}")
        print(f"Available: {', '.join(SUITES.keys())}")
        return 1
    
    # Check prerequisites
    if suite != "quick":
        errors = check_prereqs()
        if errors:
            print("Prerequisites not met:")
            for e in errors:
                print(f"  ❌ {e}")
            return 1
    
    # Check Playwright for UI tests
    if suite in ("ui", "ui-headless"):
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            print("Playwright not installed. Run:")
            print("  pip install playwright pytest-playwright")
            print("  playwright install chromium")
            return 1
    
    cmd = SUITES[suite]
    
    # Add any extra args
    if len(sys.argv) > 2:
        cmd.extend(sys.argv[2:])
    
    print(f"Running: {' '.join(cmd)}")
    print("=" * 60)
    
    result = subprocess.run(cmd)
    return result.returncode

if __name__ == "__main__":
    sys.exit(main())
