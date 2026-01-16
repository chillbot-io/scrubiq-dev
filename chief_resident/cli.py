"""Command-line interface for Chief Resident."""

import sys
import time
import argparse
from getpass import getpass
from pathlib import Path

from .config import Config
from .core import ChiefResident
from .types import PrivacyMode


def get_pin() -> str:
    """Get PIN from environment or prompt."""
    import os
    pin = os.environ.get("CHIEF_RESIDENT_PIN")
    if pin:
        return pin
    return getpass("PIN: ")


def cmd_redact(args):
    """Redact text from command line or stdin."""
    config = Config()

    if args.data_dir:
        config.data_dir = Path(args.data_dir).expanduser()

    pin = get_pin()

    with ChiefResident(config, pin=pin) as cr:
        if args.text:
            text = args.text
        else:
            text = sys.stdin.read()

        result = cr.redact(text)
        print(result.redacted)

        if args.verbose:
            print(f"\n--- {len(result.spans)} spans detected ---", file=sys.stderr)
            for span in result.spans:
                # Don't print actual PHI in verbose - use token or redacted indicator
                print(f"  {span.entity_type}: [REDACTED] ({span.confidence:.2f})", file=sys.stderr)


def cmd_restore(args):
    """Restore tokens in text."""
    config = Config()

    if args.data_dir:
        config.data_dir = Path(args.data_dir).expanduser()

    pin = get_pin()

    mode = PrivacyMode.RESEARCH
    if args.safe_harbor:
        mode = PrivacyMode.SAFE_HARBOR

    with ChiefResident(config, pin=pin) as cr:
        if args.text:
            text = args.text
        else:
            text = sys.stdin.read()

        result = cr.restore(text, mode=mode)
        print(result.restored)


def cmd_tokens(args):
    """List tokens in session."""
    config = Config()

    if args.data_dir:
        config.data_dir = Path(args.data_dir).expanduser()

    pin = get_pin()

    with ChiefResident(config, pin=pin) as cr:
        tokens = cr.get_tokens()

        if not tokens:
            print("No tokens stored.")
            return

        for t in tokens:
            print(f"{t['token']}: {t['safe_harbor']} ({t['type']})")


def cmd_audit(args):
    """Show audit log."""
    config = Config()

    if args.data_dir:
        config.data_dir = Path(args.data_dir).expanduser()

    pin = get_pin()

    with ChiefResident(config, pin=pin) as cr:
        # Verify chain first
        if args.verify:
            valid, error = cr.verify_audit_chain()
            if valid:
                print("Audit chain: VALID")
            else:
                print(f"Audit chain: INVALID - {error}")
            return

        entries = cr.get_audit_entries(limit=args.limit)

        for e in entries:
            print(f"[{e['sequence']}] {e['timestamp']} {e['event']}")
            if args.verbose:
                for k, v in e['data'].items():
                    print(f"    {k}: {v}")


def cmd_bench(args):
    """Run benchmark."""
    config = Config()

    if args.data_dir:
        config.data_dir = Path(args.data_dir).expanduser()

    pin = get_pin()

    test_texts = [
        "Patient John Smith, SSN 123-45-6789, DOB 01/15/1980",
        "Call Dr. Jane Doe at (555) 123-4567 or email jane.doe@hospital.org",
        "MRN: 12345678, Medicare: 1AB2345CD67",
        "Address: 123 Main Street, Springfield, IL 62701",
        "Credit card: 4111-1111-1111-1111, NPI: 1234567893",
    ]

    with ChiefResident(config, pin=pin) as cr:
        # Warmup
        for t in test_texts:
            cr.redact(t)

        # Benchmark
        n_iterations = args.iterations
        start = time.time()

        for _ in range(n_iterations):
            for t in test_texts:
                cr.redact(t)

        elapsed = time.time() - start
        total = n_iterations * len(test_texts)

        print("Benchmark results:")
        print(f"  Texts processed: {total}")
        print(f"  Time: {elapsed:.2f}s")
        print(f"  Throughput: {total/elapsed:.0f} texts/sec")
        print(f"  Avg latency: {elapsed/total*1000:.2f}ms")


def cmd_demo(args):
    """Run interactive demo."""
    config = Config()

    if args.data_dir:
        config.data_dir = Path(args.data_dir).expanduser()

    pin = get_pin()

    test_cases = [
        "Patient John Smith, SSN 123-45-6789",
        "Call Dr. Jane Doe at (555) 123-4567",
        "DOB: 03/15/1945, patient is 92 years old",
        "Email: patient@example.com, MRN: 12345678",
        "Credit card: 4111-1111-1111-1111",
        "Patient John Smith came in. He reported chest pain. His wife Sarah called.",
    ]

    print("=" * 60)
    print("CHIEF RESIDENT DEMO")
    print("=" * 60)

    with ChiefResident(config, pin=pin) as cr:
        for i, text in enumerate(test_cases, 1):
            print(f"\n[{i}] Original: {text}")

            result = cr.redact(text)
            print(f"    Redacted: {result.redacted}")
            print(f"    Spans: {len(result.spans)}")

            for span in result.spans:
                sh = f" → {span.safe_harbor_value}" if span.safe_harbor_value and span.safe_harbor_value != span.text else ""
                # Demo intentionally shows PHI - it's synthetic test data
                print(f"      {span.entity_type}: '{span.text}'{sh}")

        # Show tokens
        print("\n" + "=" * 60)
        print("TOKEN STORE")
        print("=" * 60)

        for t in cr.get_tokens():
            print(f"  {t['token']}: {t['original']}")

        # Verify audit
        print("\n" + "=" * 60)
        print("AUDIT")
        print("=" * 60)

        valid, error = cr.verify_audit_chain()
        entries = cr.get_audit_entries(limit=5)

        print(f"Chain valid: {valid}")
        print(f"Recent entries: {len(entries)}")


def main():
    parser = argparse.ArgumentParser(
        prog='chief-resident',
        description='PHI/PII Detection & Redaction Pipeline'
    )
    parser.add_argument('--data-dir', help='Data directory path')
    # PIN intentionally not accepted on command line - visible in process list
    # Use interactive prompt or environment variable CHIEF_RESIDENT_PIN

    subparsers = parser.add_subparsers(dest='command', help='Commands')

    # redact
    p_redact = subparsers.add_parser('redact', help='Redact text')
    p_redact.add_argument('text', nargs='?', help='Text to redact (or use stdin)')
    p_redact.add_argument('-v', '--verbose', action='store_true')

    # restore
    p_restore = subparsers.add_parser('restore', help='Restore tokens')
    p_restore.add_argument('text', nargs='?', help='Text with tokens (or use stdin)')
    p_restore.add_argument('--safe-harbor', action='store_true', help='Use Safe Harbor values')

    # tokens
    subparsers.add_parser('tokens', help='List tokens')

    # audit
    p_audit = subparsers.add_parser('audit', help='Show audit log')
    p_audit.add_argument('--verify', action='store_true', help='Verify chain integrity')
    p_audit.add_argument('--limit', type=int, default=20, help='Max entries')
    p_audit.add_argument('-v', '--verbose', action='store_true')

    # bench
    p_bench = subparsers.add_parser('bench', help='Run benchmark')
    p_bench.add_argument('-n', '--iterations', type=int, default=100)

    # demo
    subparsers.add_parser('demo', help='Run demo')

    args = parser.parse_args()

    if args.command == 'redact':
        cmd_redact(args)
    elif args.command == 'restore':
        cmd_restore(args)
    elif args.command == 'tokens':
        cmd_tokens(args)
    elif args.command == 'audit':
        cmd_audit(args)
    elif args.command == 'bench':
        cmd_bench(args)
    elif args.command == 'demo':
        cmd_demo(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
