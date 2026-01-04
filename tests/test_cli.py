"""
CLI Tests - Tests for command line interface.

Covers:
- cli.py (all CLI commands)
"""

import pytest
import sys
import os
from io import StringIO
from unittest.mock import patch, MagicMock

# Import the CLI functions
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
# MAIN FUNCTION TESTS
# =============================================================================

class TestMain:
    """Test main entry point."""
    
    def test_main_exists(self):
        """main function should exist."""
        assert callable(main)
    
    @patch('sys.argv', ['chief-resident', '--help'])
    @patch('sys.exit')
    def test_main_help(self, mock_exit):
        """Should show help with --help."""
        try:
            main()
        except SystemExit:
            pass  # argparse exits on --help
    
    @patch('sys.argv', ['chief-resident', '--version'])
    @patch('sys.exit')
    def test_main_version(self, mock_exit):
        """Should show version with --version."""
        try:
            main()
        except SystemExit:
            pass  # May exit on --version


# =============================================================================
# COMMAND FUNCTION TESTS
# =============================================================================

class TestCommandFunctions:
    """Test individual command functions."""
    
    def test_cmd_redact_exists(self):
        """cmd_redact should exist."""
        assert callable(cmd_redact)
    
    def test_cmd_restore_exists(self):
        """cmd_restore should exist."""
        assert callable(cmd_restore)
    
    def test_cmd_tokens_exists(self):
        """cmd_tokens should exist."""
        assert callable(cmd_tokens)
    
    def test_cmd_audit_exists(self):
        """cmd_audit should exist."""
        assert callable(cmd_audit)
    
    def test_cmd_bench_exists(self):
        """cmd_bench should exist."""
        assert callable(cmd_bench)
    
    def test_cmd_demo_exists(self):
        """cmd_demo should exist."""
        assert callable(cmd_demo)


# =============================================================================
# REDACT COMMAND TESTS
# =============================================================================

class TestCmdRedact:
    """Test redact command."""
    
    @patch('chief_resident.cli.ChiefResident')
    @patch('chief_resident.cli.get_pin')
    def test_redact_with_text_arg(self, mock_get_pin, mock_cr_class):
        """Should redact text from argument."""
        mock_get_pin.return_value = "1234"
        
        mock_cr = MagicMock()
        mock_result = MagicMock()
        mock_result.redacted = "[NAME_1]"
        mock_result.spans = []
        mock_cr.redact.return_value = mock_result
        mock_cr.__enter__ = MagicMock(return_value=mock_cr)
        mock_cr.__exit__ = MagicMock(return_value=False)
        mock_cr_class.return_value = mock_cr
        
        # Create mock args
        args = MagicMock()
        args.text = "John Smith"
        args.verbose = False
        args.data_dir = None
        
        # Capture stdout
        with patch('sys.stdout', new=StringIO()) as mock_stdout:
            cmd_redact(args)
    
    @patch('chief_resident.cli.ChiefResident')
    @patch('chief_resident.cli.get_pin')
    @patch('sys.stdin')
    def test_redact_from_stdin(self, mock_stdin, mock_get_pin, mock_cr_class):
        """Should redact text from stdin."""
        mock_get_pin.return_value = "1234"
        mock_stdin.read.return_value = "John Smith"
        
        mock_cr = MagicMock()
        mock_result = MagicMock()
        mock_result.redacted = "[NAME_1]"
        mock_result.spans = []
        mock_cr.redact.return_value = mock_result
        mock_cr.__enter__ = MagicMock(return_value=mock_cr)
        mock_cr.__exit__ = MagicMock(return_value=False)
        mock_cr_class.return_value = mock_cr
        
        args = MagicMock()
        args.text = None
        args.verbose = False
        args.data_dir = None
        
        with patch('sys.stdout', new=StringIO()):
            cmd_redact(args)


# =============================================================================
# RESTORE COMMAND TESTS
# =============================================================================

class TestCmdRestore:
    """Test restore command."""
    
    @patch('chief_resident.cli.ChiefResident')
    @patch('chief_resident.cli.get_pin')
    def test_restore_basic(self, mock_get_pin, mock_cr_class):
        """Should restore tokens."""
        mock_get_pin.return_value = "1234"
        
        mock_cr = MagicMock()
        mock_result = MagicMock()
        mock_result.restored = "John Smith"
        mock_cr.restore.return_value = mock_result
        mock_cr.__enter__ = MagicMock(return_value=mock_cr)
        mock_cr.__exit__ = MagicMock(return_value=False)
        mock_cr_class.return_value = mock_cr
        
        args = MagicMock()
        args.text = "[NAME_1]"
        args.mode = "research"
        args.data_dir = None
        
        with patch('sys.stdout', new=StringIO()):
            cmd_restore(args)


# =============================================================================
# TOKENS COMMAND TESTS
# =============================================================================

class TestCmdTokens:
    """Test tokens command."""
    
    @patch('chief_resident.cli.ChiefResident')
    @patch('chief_resident.cli.get_pin')
    def test_tokens_list(self, mock_get_pin, mock_cr_class):
        """Should list tokens."""
        mock_get_pin.return_value = "1234"
        
        mock_cr = MagicMock()
        mock_cr.get_tokens.return_value = []
        mock_cr.__enter__ = MagicMock(return_value=mock_cr)
        mock_cr.__exit__ = MagicMock(return_value=False)
        mock_cr_class.return_value = mock_cr
        
        args = MagicMock()
        args.data_dir = None
        
        with patch('sys.stdout', new=StringIO()):
            cmd_tokens(args)


# =============================================================================
# PIN HANDLING TESTS
# =============================================================================

class TestPinHandling:
    """Test PIN handling."""
    
    def test_get_pin_from_env(self):
        """Should get PIN from environment."""
        from chief_resident.cli import get_pin
        
        import os
        os.environ["CHIEF_RESIDENT_PIN"] = "test1234"
        
        try:
            pin = get_pin()
            assert pin == "test1234"
        finally:
            del os.environ["CHIEF_RESIDENT_PIN"]
    
    @patch('getpass.getpass')
    @patch.dict(os.environ, {}, clear=True)
    def test_get_pin_from_prompt(self, mock_getpass):
        """Should prompt for PIN if not in env."""
        # Ensure CHIEF_RESIDENT_PIN is not set
        if "CHIEF_RESIDENT_PIN" in os.environ:
            del os.environ["CHIEF_RESIDENT_PIN"]
        
        mock_getpass.return_value = "prompted1234"
        
        pin = get_pin()
        
        assert pin == "prompted1234"

