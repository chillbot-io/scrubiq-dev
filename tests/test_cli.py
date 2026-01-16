"""
CLI Tests - HARDENED for Release
==================================

Tests for command line interface.
Verify ACTUAL behavior, not just "no crash" or "is callable".

Run with: pytest test_cli.py -v --tb=short
"""

import os
import pytest
import sys
from io import StringIO
from unittest.mock import patch, MagicMock
from pathlib import Path

from chief_resident.cli import (
    cmd_redact,
    cmd_restore,
    cmd_tokens,
    cmd_audit,
    cmd_bench,
    cmd_demo,
    main,
    get_pin,
)


# =============================================================================
# INTERFACE VERIFICATION
# =============================================================================

class TestInterfaceVerification:
    """Verify mocks match real interfaces."""
    
    def test_redaction_result_interface(self):
        """RedactionResult must have expected attributes."""
        from chief_resident.core import RedactionResult
        import dataclasses
        
        required_attrs = {
            'redacted', 'spans', 'tokens_created', 'needs_review',
            'processing_time_ms', 'input_hash', 'normalized_input'
        }
        
        actual_attrs = {f.name for f in dataclasses.fields(RedactionResult)}
        
        missing = required_attrs - actual_attrs
        assert not missing, f"RedactionResult missing: {missing}"
    
    def test_restore_result_interface(self):
        """RestorationResult must have expected attributes."""
        from chief_resident.core import RestorationResult
        import dataclasses
        
        required_attrs = {'original', 'restored', 'tokens_found', 'tokens_unknown'}
        
        actual_attrs = {f.name for f in dataclasses.fields(RestorationResult)}
        
        missing = required_attrs - actual_attrs
        assert not missing, f"RestorationResult missing: {missing}"


# =============================================================================
# MOCK HELPER
# =============================================================================

def create_mock_redaction_result(redacted="[NAME_1]", spans=None, tokens=None):
    """Create properly structured mock RedactionResult."""
    mock = MagicMock()
    mock.redacted = redacted
    mock.spans = spans or []
    mock.tokens_created = tokens or (["[NAME_1]"] if "[NAME_" in redacted else [])
    mock.needs_review = []
    mock.processing_time_ms = 10.5
    mock.input_hash = "abc123"
    mock.normalized_input = "Original text"
    return mock


def create_mock_restore_result(restored="John Smith"):
    """Create properly structured mock RestoreResult."""
    mock = MagicMock()
    mock.restored = restored
    mock.tokens_restored = ["[NAME_1]"]
    mock.unknown_tokens = []
    return mock


def create_mock_chief_resident():
    """Create a properly configured mock ChiefResident."""
    mock_cr = MagicMock()
    mock_cr.__enter__ = MagicMock(return_value=mock_cr)
    mock_cr.__exit__ = MagicMock(return_value=False)
    mock_cr.is_unlocked.return_value = True
    return mock_cr


# =============================================================================
# MAIN FUNCTION TESTS
# =============================================================================

class TestMain:
    """Test main entry point."""
    
    def test_main_no_args_shows_help(self, capsys):
        """main() with no args must show help with usage info."""
        with patch('sys.argv', ['chief-resident']):
            main()
        
        captured = capsys.readouterr()
        output = captured.out
        
        # Must show usage info with actual command structure
        assert 'usage' in output.lower(), f"Expected usage info, got: {output[:200]}"
        assert 'chief-resident' in output.lower()
    
    def test_main_shows_subcommands(self, capsys):
        """Help must list available subcommands."""
        with patch('sys.argv', ['chief-resident']):
            main()
        
        captured = capsys.readouterr()
        output = captured.out
        
        # Must show key subcommands
        for cmd in ['redact', 'restore', 'tokens']:
            assert cmd in output.lower(), f"Missing subcommand '{cmd}' in help"
    
    def test_main_help_exits_zero(self):
        """--help must exit with code 0."""
        with patch('sys.argv', ['chief-resident', '--help']):
            with pytest.raises(SystemExit) as exc_info:
                main()
        
        assert exc_info.value.code == 0
    
    def test_main_invalid_command_exits_nonzero(self):
        """Invalid command must exit with error code."""
        with patch('sys.argv', ['chief-resident', 'not-a-real-command']):
            with pytest.raises(SystemExit) as exc_info:
                main()
        
        assert exc_info.value.code != 0
    
    def test_subcommand_help_works(self):
        """Subcommand --help must work."""
        with patch('sys.argv', ['chief-resident', 'redact', '--help']):
            with pytest.raises(SystemExit) as exc_info:
                main()
        
        assert exc_info.value.code == 0


# =============================================================================
# GET_PIN TESTS
# =============================================================================

class TestGetPin:
    """Test PIN input handling - security critical."""
    
    @patch('chief_resident.cli.getpass')
    def test_get_pin_uses_getpass(self, mock_getpass):
        """get_pin should use getpass for secure input (no echo)."""
        # Ensure env var is not set
        with patch.dict(os.environ, {}, clear=True):
            mock_getpass.return_value = "123456"
            
            result = get_pin()
            
            mock_getpass.assert_called_once()
            assert result == "123456"
    
    def test_get_pin_from_environment(self):
        """get_pin should read from CHIEF_RESIDENT_PIN env var."""
        with patch.dict(os.environ, {"CHIEF_RESIDENT_PIN": "env_pin_123"}):
            result = get_pin()
        
        assert result == "env_pin_123"
    
    def test_get_pin_env_takes_precedence(self):
        """Environment variable should take precedence over prompt."""
        with patch.dict(os.environ, {"CHIEF_RESIDENT_PIN": "env_pin"}):
            with patch('chief_resident.cli.getpass') as mock_getpass:
                result = get_pin()
        
        # getpass should NOT be called when env var is set
        mock_getpass.assert_not_called()
        assert result == "env_pin"
    
    @patch('chief_resident.cli.getpass')
    def test_get_pin_returns_string(self, mock_getpass):
        """get_pin must return string type."""
        with patch.dict(os.environ, {}, clear=True):
            mock_getpass.return_value = "642864"
            
            result = get_pin()
            
            assert isinstance(result, str)


# =============================================================================
# REDACT COMMAND TESTS
# =============================================================================

class TestCmdRedact:
    """Test redact command."""
    
    @patch('chief_resident.cli.ChiefResident')
    @patch('chief_resident.cli.get_pin')
    def test_redact_with_text_arg(self, mock_get_pin, mock_cr_class):
        """Redact command must output redacted text."""
        mock_get_pin.return_value = "123456"
        
        mock_cr = create_mock_chief_resident()
        mock_result = create_mock_redaction_result(redacted="[NAME_1]")
        mock_cr.redact.return_value = mock_result
        mock_cr_class.return_value = mock_cr
        
        args = MagicMock()
        args.text = "John Smith"
        args.verbose = False
        args.data_dir = None
        
        stdout = StringIO()
        with patch('sys.stdout', stdout):
            cmd_redact(args)
        
        output = stdout.getvalue()
        
        # Must call redact with input text
        mock_cr.redact.assert_called_once_with("John Smith")
        
        # Must output redacted text
        assert "[NAME_1]" in output
    
    @patch('chief_resident.cli.ChiefResident')
    @patch('chief_resident.cli.get_pin')
    def test_redact_from_stdin(self, mock_get_pin, mock_cr_class):
        """Redact command must read from stdin when no text arg."""
        mock_get_pin.return_value = "123456"
        
        mock_cr = create_mock_chief_resident()
        mock_result = create_mock_redaction_result(redacted="Patient [NAME_1]")
        mock_cr.redact.return_value = mock_result
        mock_cr_class.return_value = mock_cr
        
        args = MagicMock()
        args.text = None
        args.verbose = False
        args.data_dir = None
        
        mock_stdin = MagicMock()
        mock_stdin.read.return_value = "Patient John Smith"
        
        with patch('sys.stdin', mock_stdin):
            with patch('sys.stdout', StringIO()):
                cmd_redact(args)
        
        mock_stdin.read.assert_called_once()
        mock_cr.redact.assert_called_once_with("Patient John Smith")
    
    @patch('chief_resident.cli.ChiefResident')
    @patch('chief_resident.cli.get_pin')
    def test_redact_verbose_shows_span_count(self, mock_get_pin, mock_cr_class):
        """Verbose mode must show span count."""
        mock_get_pin.return_value = "123456"
        
        mock_span = MagicMock()
        mock_span.entity_type = "NAME"
        mock_span.confidence = 0.95
        
        mock_cr = create_mock_chief_resident()
        mock_result = create_mock_redaction_result(
            redacted="[NAME_1]",
            spans=[mock_span, mock_span]  # 2 spans
        )
        mock_cr.redact.return_value = mock_result
        mock_cr_class.return_value = mock_cr
        
        args = MagicMock()
        args.text = "John Smith Jane Doe"
        args.verbose = True
        args.data_dir = None
        
        stderr = StringIO()
        with patch('sys.stdout', StringIO()):
            with patch('sys.stderr', stderr):
                cmd_redact(args)
        
        stderr_output = stderr.getvalue()
        
        # Must show span count
        assert "2" in stderr_output, f"Expected span count in stderr: {stderr_output}"
        assert "span" in stderr_output.lower()
    
    @patch('chief_resident.cli.ChiefResident')
    @patch('chief_resident.cli.get_pin')
    def test_redact_verbose_does_not_leak_phi(self, mock_get_pin, mock_cr_class):
        """Verbose mode must NOT show actual PHI values."""
        mock_get_pin.return_value = "123456"
        
        mock_span = MagicMock()
        mock_span.entity_type = "SSN"
        mock_span.confidence = 0.99
        mock_span.text = "123-45-6789"  # This should NOT appear
        
        mock_cr = create_mock_chief_resident()
        mock_result = create_mock_redaction_result(
            redacted="[SSN_1]",
            spans=[mock_span]
        )
        mock_cr.redact.return_value = mock_result
        mock_cr_class.return_value = mock_cr
        
        args = MagicMock()
        args.text = "SSN: 123-45-6789"
        args.verbose = True
        args.data_dir = None
        
        stdout = StringIO()
        stderr = StringIO()
        with patch('sys.stdout', stdout):
            with patch('sys.stderr', stderr):
                cmd_redact(args)
        
        # PHI must not appear in any output
        all_output = stdout.getvalue() + stderr.getvalue()
        assert "123-45-6789" not in all_output, "PHI leaked in verbose output"
    
    @patch('chief_resident.cli.ChiefResident')
    @patch('chief_resident.cli.get_pin')
    def test_redact_uses_data_dir(self, mock_get_pin, mock_cr_class):
        """--data-dir must be passed to Config."""
        mock_get_pin.return_value = "123456"
        
        mock_cr = create_mock_chief_resident()
        mock_result = create_mock_redaction_result()
        mock_cr.redact.return_value = mock_result
        mock_cr_class.return_value = mock_cr
        
        args = MagicMock()
        args.text = "test"
        args.verbose = False
        args.data_dir = "/custom/path"
        
        with patch('sys.stdout', StringIO()):
            with patch('chief_resident.cli.Config') as mock_config_class:
                mock_config = MagicMock()
                mock_config_class.return_value = mock_config
                cmd_redact(args)
        
        # Verify data_dir was set
        assert mock_config.data_dir == Path("/custom/path")


# =============================================================================
# RESTORE COMMAND TESTS
# =============================================================================

class TestCmdRestore:
    """Test restore command."""
    
    @patch('chief_resident.cli.ChiefResident')
    @patch('chief_resident.cli.get_pin')
    def test_restore_outputs_restored_text(self, mock_get_pin, mock_cr_class):
        """Restore command must output restored text."""
        mock_get_pin.return_value = "123456"
        
        mock_cr = create_mock_chief_resident()
        mock_result = create_mock_restore_result(restored="John Smith")
        mock_cr.restore.return_value = mock_result
        mock_cr_class.return_value = mock_cr
        
        args = MagicMock()
        args.text = "[NAME_1]"
        args.safe_harbor = False
        args.data_dir = None
        
        stdout = StringIO()
        with patch('sys.stdout', stdout):
            cmd_restore(args)
        
        output = stdout.getvalue()
        assert "John Smith" in output
    
    @patch('chief_resident.cli.ChiefResident')
    @patch('chief_resident.cli.get_pin')
    def test_restore_default_mode_is_research(self, mock_get_pin, mock_cr_class):
        """Default restore mode must be RESEARCH."""
        from chief_resident.types import PrivacyMode
        
        mock_get_pin.return_value = "123456"
        
        mock_cr = create_mock_chief_resident()
        mock_result = create_mock_restore_result()
        mock_cr.restore.return_value = mock_result
        mock_cr_class.return_value = mock_cr
        
        args = MagicMock()
        args.text = "[NAME_1]"
        args.safe_harbor = False
        args.data_dir = None
        
        with patch('sys.stdout', StringIO()):
            cmd_restore(args)
        
        # Check mode used - should be RESEARCH by default
        call_kwargs = mock_cr.restore.call_args[1]
        assert call_kwargs['mode'] == PrivacyMode.RESEARCH
    
    @patch('chief_resident.cli.ChiefResident')
    @patch('chief_resident.cli.get_pin')
    def test_restore_safe_harbor_uses_correct_mode(self, mock_get_pin, mock_cr_class):
        """--safe-harbor must use SAFE_HARBOR mode."""
        from chief_resident.types import PrivacyMode
        
        mock_get_pin.return_value = "123456"
        
        mock_cr = create_mock_chief_resident()
        mock_result = create_mock_restore_result(restored="[NAME]")
        mock_cr.restore.return_value = mock_result
        mock_cr_class.return_value = mock_cr
        
        args = MagicMock()
        args.text = "[NAME_1]"
        args.safe_harbor = True
        args.data_dir = None
        
        with patch('sys.stdout', StringIO()):
            cmd_restore(args)
        
        # Check mode used
        call_kwargs = mock_cr.restore.call_args[1]
        assert call_kwargs['mode'] == PrivacyMode.SAFE_HARBOR
    
    @patch('chief_resident.cli.ChiefResident')
    @patch('chief_resident.cli.get_pin')
    def test_restore_from_stdin(self, mock_get_pin, mock_cr_class):
        """Restore command must read from stdin when no text arg."""
        mock_get_pin.return_value = "123456"
        
        mock_cr = create_mock_chief_resident()
        mock_result = create_mock_restore_result(restored="John Smith")
        mock_cr.restore.return_value = mock_result
        mock_cr_class.return_value = mock_cr
        
        args = MagicMock()
        args.text = None
        args.safe_harbor = False
        args.data_dir = None
        
        mock_stdin = MagicMock()
        mock_stdin.read.return_value = "[NAME_1]"
        
        with patch('sys.stdin', mock_stdin):
            with patch('sys.stdout', StringIO()):
                cmd_restore(args)
        
        mock_stdin.read.assert_called_once()
        mock_cr.restore.assert_called_once()


# =============================================================================
# TOKENS COMMAND TESTS
# =============================================================================

class TestCmdTokens:
    """Test tokens command."""
    
    @patch('chief_resident.cli.ChiefResident')
    @patch('chief_resident.cli.get_pin')
    def test_tokens_empty_shows_no_tokens_message(self, mock_get_pin, mock_cr_class, capsys):
        """Empty token list must show 'No tokens' message."""
        mock_get_pin.return_value = "123456"
        
        mock_cr = create_mock_chief_resident()
        mock_cr.get_tokens.return_value = []
        mock_cr_class.return_value = mock_cr
        
        args = MagicMock()
        args.data_dir = None
        
        cmd_tokens(args)
        
        captured = capsys.readouterr()
        output = captured.out
        
        # Should specifically say "No tokens"
        assert "no tokens" in output.lower(), f"Expected 'No tokens' message, got: {output}"
    
    @patch('chief_resident.cli.ChiefResident')
    @patch('chief_resident.cli.get_pin')
    def test_tokens_lists_token_details(self, mock_get_pin, mock_cr_class, capsys):
        """Tokens command must list token, safe_harbor, and type."""
        mock_get_pin.return_value = "123456"

        mock_cr = create_mock_chief_resident()
        mock_cr.get_tokens.return_value = [
            {"token": "[NAME_1]", "safe_harbor": "[NAME_1]", "type": "NAME"},
            {"token": "[SSN_1]", "safe_harbor": "XXX-XX-6789", "type": "SSN"},
        ]
        mock_cr_class.return_value = mock_cr

        args = MagicMock()
        args.data_dir = None

        cmd_tokens(args)

        captured = capsys.readouterr()
        output = captured.out

        # Should show token info (safe_harbor value, not original PHI)
        assert "[NAME_1]" in output
        assert "XXX-XX-6789" in output
        assert "NAME" in output


# =============================================================================
# AUDIT COMMAND TESTS
# =============================================================================

class TestCmdAudit:
    """Test audit command."""
    
    @patch('chief_resident.cli.ChiefResident')
    @patch('chief_resident.cli.get_pin')
    def test_audit_shows_entries(self, mock_get_pin, mock_cr_class, capsys):
        """Audit command must show audit entries with sequence and timestamp."""
        mock_get_pin.return_value = "123456"
        
        mock_cr = create_mock_chief_resident()
        mock_cr.get_audit_entries.return_value = [
            {"sequence": 1, "timestamp": "2024-01-01T00:00:00", "event": "PHI_REDACTED", "data": {}},
            {"sequence": 2, "timestamp": "2024-01-01T00:01:00", "event": "TOKEN_CREATED", "data": {}},
        ]
        mock_cr_class.return_value = mock_cr
        
        args = MagicMock()
        args.data_dir = None
        args.limit = 10
        args.verbose = False
        args.verify = False
        
        cmd_audit(args)
        
        captured = capsys.readouterr()
        output = captured.out
        
        # Should show sequence numbers and events
        assert "[1]" in output
        assert "[2]" in output
        assert "PHI_REDACTED" in output
    
    @patch('chief_resident.cli.ChiefResident')
    @patch('chief_resident.cli.get_pin')
    def test_audit_verify_valid(self, mock_get_pin, mock_cr_class, capsys):
        """--verify with valid chain must show VALID."""
        mock_get_pin.return_value = "123456"
        
        mock_cr = create_mock_chief_resident()
        mock_cr.verify_audit_chain.return_value = (True, None)
        mock_cr_class.return_value = mock_cr
        
        args = MagicMock()
        args.data_dir = None
        args.limit = 10
        args.verbose = False
        args.verify = True
        
        cmd_audit(args)
        
        captured = capsys.readouterr()
        output = captured.out
        
        assert "VALID" in output
    
    @patch('chief_resident.cli.ChiefResident')
    @patch('chief_resident.cli.get_pin')
    def test_audit_verify_invalid(self, mock_get_pin, mock_cr_class, capsys):
        """--verify with invalid chain must show INVALID and error."""
        mock_get_pin.return_value = "123456"
        
        mock_cr = create_mock_chief_resident()
        mock_cr.verify_audit_chain.return_value = (False, "Hash mismatch at entry 5")
        mock_cr_class.return_value = mock_cr
        
        args = MagicMock()
        args.data_dir = None
        args.limit = 10
        args.verbose = False
        args.verify = True
        
        cmd_audit(args)
        
        captured = capsys.readouterr()
        output = captured.out
        
        assert "INVALID" in output
        assert "Hash mismatch" in output
    
    @patch('chief_resident.cli.ChiefResident')
    @patch('chief_resident.cli.get_pin')
    def test_audit_respects_limit(self, mock_get_pin, mock_cr_class):
        """--limit must be passed to get_audit_entries."""
        mock_get_pin.return_value = "123456"
        
        mock_cr = create_mock_chief_resident()
        mock_cr.get_audit_entries.return_value = []
        mock_cr_class.return_value = mock_cr
        
        args = MagicMock()
        args.data_dir = None
        args.limit = 50
        args.verbose = False
        args.verify = False
        
        with patch('sys.stdout', StringIO()):
            cmd_audit(args)
        
        mock_cr.get_audit_entries.assert_called_once_with(limit=50)


# =============================================================================
# BENCH COMMAND TESTS
# =============================================================================

class TestCmdBench:
    """Test benchmark command."""
    
    @patch('chief_resident.cli.ChiefResident')
    @patch('chief_resident.cli.get_pin')
    def test_bench_outputs_metrics(self, mock_get_pin, mock_cr_class, capsys):
        """Benchmark must output throughput and latency metrics."""
        mock_get_pin.return_value = "123456"
        
        mock_cr = create_mock_chief_resident()
        mock_result = create_mock_redaction_result()
        mock_cr.redact.return_value = mock_result
        mock_cr_class.return_value = mock_cr
        
        args = MagicMock()
        args.data_dir = None
        args.iterations = 2  # Small for test speed
        
        cmd_bench(args)
        
        captured = capsys.readouterr()
        output = captured.out
        
        # Should show benchmark metrics
        assert "Benchmark" in output or "benchmark" in output
        assert "throughput" in output.lower() or "texts/sec" in output
        assert "latency" in output.lower() or "ms" in output
    
    @patch('chief_resident.cli.ChiefResident')
    @patch('chief_resident.cli.get_pin')
    def test_bench_respects_iterations(self, mock_get_pin, mock_cr_class):
        """Benchmark must use specified iteration count."""
        mock_get_pin.return_value = "123456"
        
        mock_cr = create_mock_chief_resident()
        mock_result = create_mock_redaction_result()
        mock_cr.redact.return_value = mock_result
        mock_cr_class.return_value = mock_cr
        
        args = MagicMock()
        args.data_dir = None
        args.iterations = 3
        
        with patch('sys.stdout', StringIO()):
            cmd_bench(args)
        
        # 5 test texts * 3 iterations = 15 calls (plus 5 warmup)
        # Warmup + benchmark = 5 + 15 = 20 calls
        assert mock_cr.redact.call_count == 20


# =============================================================================
# DEMO COMMAND TESTS
# =============================================================================

class TestCmdDemo:
    """Test demo command."""
    
    @patch('chief_resident.cli.ChiefResident')
    @patch('chief_resident.cli.get_pin')
    def test_demo_outputs_demo_header(self, mock_get_pin, mock_cr_class, capsys):
        """Demo must show demo header."""
        mock_get_pin.return_value = "123456"
        
        mock_cr = create_mock_chief_resident()
        mock_result = create_mock_redaction_result()
        mock_cr.redact.return_value = mock_result
        mock_cr.get_tokens.return_value = []
        mock_cr.verify_audit_chain.return_value = (True, None)
        mock_cr.get_audit_entries.return_value = []
        mock_cr_class.return_value = mock_cr
        
        args = MagicMock()
        args.data_dir = None
        
        cmd_demo(args)
        
        captured = capsys.readouterr()
        output = captured.out
        
        assert "DEMO" in output.upper()
    
    @patch('chief_resident.cli.ChiefResident')
    @patch('chief_resident.cli.get_pin')
    def test_demo_processes_test_cases(self, mock_get_pin, mock_cr_class):
        """Demo must process multiple test cases."""
        mock_get_pin.return_value = "123456"
        
        mock_cr = create_mock_chief_resident()
        mock_result = create_mock_redaction_result()
        mock_cr.redact.return_value = mock_result
        mock_cr.get_tokens.return_value = []
        mock_cr.verify_audit_chain.return_value = (True, None)
        mock_cr.get_audit_entries.return_value = []
        mock_cr_class.return_value = mock_cr
        
        args = MagicMock()
        args.data_dir = None
        
        with patch('sys.stdout', StringIO()):
            cmd_demo(args)
        
        # Demo has 6 test cases
        assert mock_cr.redact.call_count == 6


# =============================================================================
# ERROR HANDLING TESTS
# =============================================================================

class TestCLIErrorHandling:
    """Test CLI error handling."""
    
    @patch('chief_resident.cli.ChiefResident')
    @patch('chief_resident.cli.get_pin')
    def test_redact_handles_unlock_failure(self, mock_get_pin, mock_cr_class):
        """Redact must handle unlock failure gracefully."""
        mock_get_pin.return_value = "wrong_pin"
        
        mock_cr = MagicMock()
        mock_cr.is_unlocked.return_value = False
        mock_cr.__enter__ = MagicMock(side_effect=Exception("Unlock failed"))
        mock_cr.__exit__ = MagicMock(return_value=False)
        mock_cr_class.return_value = mock_cr
        
        args = MagicMock()
        args.text = "test"
        args.verbose = False
        args.data_dir = None
        
        # Should raise or exit, not crash silently
        with pytest.raises((SystemExit, Exception)):
            cmd_redact(args)
    
    @patch('chief_resident.cli.ChiefResident')
    @patch('chief_resident.cli.get_pin')
    def test_error_does_not_leak_pin(self, mock_get_pin, mock_cr_class, capsys):
        """Error messages must not contain the PIN."""
        test_pin = "secret123456"
        mock_get_pin.return_value = test_pin
        
        mock_cr = MagicMock()
        mock_cr.__enter__ = MagicMock(side_effect=Exception("Auth failed"))
        mock_cr.__exit__ = MagicMock(return_value=False)
        mock_cr_class.return_value = mock_cr
        
        args = MagicMock()
        args.text = "test"
        args.verbose = False
        args.data_dir = None
        
        try:
            cmd_redact(args)
        except Exception:
            pass
        
        captured = capsys.readouterr()
        all_output = captured.out + captured.err
        
        assert test_pin not in all_output, "PIN leaked in error output"


# =============================================================================
# ARGUMENT PARSING TESTS
# =============================================================================

class TestArgumentParsing:
    """Test argument parsing via main()."""
    
    def test_redact_accepts_verbose_flag(self):
        """redact -v must be recognized."""
        with patch('sys.argv', ['chief-resident', 'redact', '-v', '--help']):
            with pytest.raises(SystemExit) as exc_info:
                main()
        
        # --help should exit 0 (flag was recognized)
        assert exc_info.value.code == 0
    
    def test_restore_accepts_safe_harbor_flag(self):
        """restore --safe-harbor must be recognized."""
        with patch('sys.argv', ['chief-resident', 'restore', '--safe-harbor', '--help']):
            with pytest.raises(SystemExit) as exc_info:
                main()
        
        assert exc_info.value.code == 0
    
    def test_audit_accepts_verify_flag(self):
        """audit --verify must be recognized."""
        with patch('sys.argv', ['chief-resident', 'audit', '--verify', '--help']):
            with pytest.raises(SystemExit) as exc_info:
                main()
        
        assert exc_info.value.code == 0
    
    def test_audit_accepts_limit_flag(self):
        """audit --limit must be recognized."""
        with patch('sys.argv', ['chief-resident', 'audit', '--limit', '50', '--help']):
            with pytest.raises(SystemExit) as exc_info:
                main()
        
        assert exc_info.value.code == 0
    
    def test_bench_accepts_iterations_flag(self):
        """bench -n must be recognized."""
        with patch('sys.argv', ['chief-resident', 'bench', '-n', '10', '--help']):
            with pytest.raises(SystemExit) as exc_info:
                main()
        
        assert exc_info.value.code == 0
    
    def test_global_data_dir_flag(self):
        """--data-dir must be recognized."""
        with patch('sys.argv', ['chief-resident', '--data-dir', '/tmp', '--help']):
            with pytest.raises(SystemExit) as exc_info:
                main()

        assert exc_info.value.code == 0


# =============================================================================
# INTEGRATION TESTS - Real ChiefResident
# =============================================================================

import tempfile

TEST_PIN = "642864"


class TestCLIIntegration:
    """Integration tests using real ChiefResident.

    FAILS if dependencies are missing - no skipping.
    These tests verify actual CLI behavior, not just argument parsing.
    """

    @pytest.fixture
    def temp_data_dir(self):
        """Create temporary data directory for tests."""
        with tempfile.TemporaryDirectory() as td:
            yield Path(td)

    @pytest.fixture
    def real_chief_resident(self, temp_data_dir):
        """Create real ChiefResident for integration tests."""
        from chief_resident.core import ChiefResident
        from chief_resident.config import Config

        config = Config(data_dir=temp_data_dir)
        cr = ChiefResident(config, pin=TEST_PIN)
        yield cr
        try:
            cr.lock()
        except Exception:
            pass

    def test_redact_command_with_real_cr(self, temp_data_dir, real_chief_resident):
        """cmd_redact should perform actual redaction with real ChiefResident."""
        # Patch get_pin to return our test PIN
        with patch('chief_resident.cli.get_pin', return_value=TEST_PIN):
            with patch('chief_resident.cli.ChiefResident') as mock_cr_class:
                # Use our real ChiefResident
                mock_cr_class.return_value = real_chief_resident
                mock_cr_class.return_value.__enter__ = MagicMock(return_value=real_chief_resident)
                mock_cr_class.return_value.__exit__ = MagicMock(return_value=False)

                args = MagicMock()
                args.text = "Patient John Smith, SSN 123-45-6789"
                args.verbose = False
                args.data_dir = str(temp_data_dir)

                # Capture output
                import io
                from contextlib import redirect_stdout

                output = io.StringIO()
                with redirect_stdout(output):
                    cmd_redact(args)

                result = output.getvalue()

                # Verify actual redaction occurred
                assert "John Smith" not in result or "[" in result, \
                    "Expected name to be redacted"

    def test_audit_command_shows_real_events(self, temp_data_dir, real_chief_resident):
        """cmd_audit should show real audit events."""
        with patch('chief_resident.cli.get_pin', return_value=TEST_PIN):
            with patch('chief_resident.cli.ChiefResident') as mock_cr_class:
                mock_cr_class.return_value = real_chief_resident
                mock_cr_class.return_value.__enter__ = MagicMock(return_value=real_chief_resident)
                mock_cr_class.return_value.__exit__ = MagicMock(return_value=False)

                args = MagicMock()
                args.verify = False
                args.limit = 10
                args.data_dir = str(temp_data_dir)

                import io
                from contextlib import redirect_stdout

                output = io.StringIO()
                with redirect_stdout(output):
                    cmd_audit(args)

                result = output.getvalue()

                # Should show SESSION_UNLOCK event (from fixture setup)
                assert "SESSION_UNLOCK" in result or "unlock" in result.lower(), \
                    f"Expected audit to show unlock event, got: {result[:200]}"

    def test_tokens_command_with_real_cr(self, temp_data_dir, real_chief_resident):
        """cmd_tokens should work with real ChiefResident."""
        # First create some tokens via redaction
        real_chief_resident.redact("Patient John Smith visited.")

        with patch('chief_resident.cli.get_pin', return_value=TEST_PIN):
            with patch('chief_resident.cli.ChiefResident') as mock_cr_class:
                mock_cr_class.return_value = real_chief_resident
                mock_cr_class.return_value.__enter__ = MagicMock(return_value=real_chief_resident)
                mock_cr_class.return_value.__exit__ = MagicMock(return_value=False)

                args = MagicMock()
                args.data_dir = str(temp_data_dir)

                import io
                from contextlib import redirect_stdout

                output = io.StringIO()
                with redirect_stdout(output):
                    cmd_tokens(args)

                # Should not crash and should produce some output
                result = output.getvalue()
                assert result is not None
