"""
Tests for SecretsDetector - API keys, tokens, credentials detection.

Tests cover:
- AWS keys (Access Key ID, Secret Key, Session Token)
- GitHub tokens (all prefixes: ghp_, gho_, ghs_, ghu_, ghr_)
- GitLab tokens (glpat-, glptt-, glrt-)
- Slack tokens and webhooks
- Stripe keys (live, test, restricted, webhook)
- Google API keys and OAuth
- Twilio credentials
- SendGrid, Mailchimp, Datadog keys
- Discord tokens and webhooks
- NPM, PyPI, NuGet tokens
- Private keys (PEM format)
- JWTs
- Database connection strings
- Azure storage keys and SAS tokens
- Generic secrets in config
"""

import pytest
import base64

from chief_resident.detectors.secrets import SecretsDetector


@pytest.fixture
def detector():
    return SecretsDetector()


# =============================================================================
# AWS CREDENTIALS
# =============================================================================

class TestAWSDetection:
    """Tests for AWS credential detection."""

    def test_aws_access_key_akia(self, detector):
        """Detect AWS Access Key ID with AKIA prefix."""
        text = "AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE"
        spans = detector.detect(text)

        assert len(spans) >= 1
        aws_span = next((s for s in spans if s.entity_type == 'AWS_ACCESS_KEY'), None)
        assert aws_span is not None
        assert aws_span.text == "AKIAIOSFODNN7EXAMPLE"
        assert aws_span.confidence >= 0.99

    def test_aws_access_key_asia(self, detector):
        """Detect temporary AWS credentials (ASIA prefix)."""
        # ASIA prefix + 16 alphanumeric chars
        text = "Access key: ASIA1234567890123456"
        spans = detector.detect(text)

        aws_spans = [s for s in spans if s.entity_type == 'AWS_ACCESS_KEY']
        assert len(aws_spans) == 1
        assert aws_spans[0].text == "ASIA1234567890123456"

    def test_aws_secret_key_contextual(self, detector):
        """Detect AWS Secret Key with context."""
        text = 'aws_secret_access_key = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"'
        spans = detector.detect(text)

        secret_spans = [s for s in spans if s.entity_type == 'AWS_SECRET_KEY']
        assert len(secret_spans) == 1
        assert "wJalrXUtnFEMI" in secret_spans[0].text

    def test_aws_session_token(self, detector):
        """Detect AWS Session Token."""
        token = "A" * 100 + "B" * 100  # Long base64-like token
        text = f'aws_session_token="{token}"'
        spans = detector.detect(text)

        session_spans = [s for s in spans if s.entity_type == 'AWS_SESSION_TOKEN']
        assert len(session_spans) == 1


# =============================================================================
# GITHUB TOKENS
# =============================================================================

class TestGitHubDetection:
    """Tests for GitHub token detection."""

    @pytest.mark.parametrize("prefix,description", [
        ("ghp_", "Personal access token"),
        ("gho_", "OAuth access token"),
        ("ghu_", "User-to-server token"),
        ("ghs_", "Server-to-server token"),
        ("ghr_", "Refresh token"),
    ])
    def test_github_token_prefixes(self, detector, prefix, description):
        """Detect GitHub tokens with all valid prefixes."""
        token = f"{prefix}{'a' * 36}"  # 36 alphanumeric chars after prefix
        text = f"GITHUB_TOKEN={token}"
        spans = detector.detect(text)

        gh_spans = [s for s in spans if s.entity_type == 'GITHUB_TOKEN']
        assert len(gh_spans) == 1, f"Failed for {description}"
        assert gh_spans[0].text == token
        assert gh_spans[0].confidence >= 0.99

    def test_github_app_token_v1(self, detector):
        """Detect older GitHub App installation token format."""
        text = "token: v1.1234567890abcdef1234567890abcdef12345678"
        spans = detector.detect(text)

        gh_spans = [s for s in spans if s.entity_type == 'GITHUB_TOKEN']
        assert len(gh_spans) == 1


# =============================================================================
# GITLAB TOKENS
# =============================================================================

class TestGitLabDetection:
    """Tests for GitLab token detection."""

    def test_gitlab_personal_access_token(self, detector):
        """Detect GitLab PAT."""
        text = "GITLAB_TOKEN=glpat-ABCDEFghijKL123456_-ab"
        spans = detector.detect(text)

        gl_spans = [s for s in spans if s.entity_type == 'GITLAB_TOKEN']
        assert len(gl_spans) == 1
        assert "glpat-" in gl_spans[0].text

    def test_gitlab_pipeline_token(self, detector):
        """Detect GitLab pipeline token."""
        text = "CI_JOB_TOKEN=glptt-12345678901234567890"
        spans = detector.detect(text)

        gl_spans = [s for s in spans if s.entity_type == 'GITLAB_TOKEN']
        assert len(gl_spans) == 1

    def test_gitlab_runner_token(self, detector):
        """Detect GitLab runner token."""
        # glrt- prefix + 20+ alphanumeric chars
        text = "RUNNER_TOKEN=glrt-ABCdefGHI1234567890AB"
        spans = detector.detect(text)

        gl_spans = [s for s in spans if s.entity_type == 'GITLAB_TOKEN']
        assert len(gl_spans) == 1


# =============================================================================
# SLACK TOKENS
# =============================================================================

class TestSlackDetection:
    """Tests for Slack credential detection."""

    def test_slack_bot_token(self, detector):
        """Detect Slack bot token."""
        text = "SLACK_BOT_TOKEN=xoxb-1234567890-1234567890123-abcdefghijklmnopqrstuvwx"
        spans = detector.detect(text)

        slack_spans = [s for s in spans if s.entity_type == 'SLACK_TOKEN']
        assert len(slack_spans) == 1
        assert "xoxb-" in slack_spans[0].text

    def test_slack_user_token(self, detector):
        """Detect Slack user token."""
        text = "token: xoxp-1234567890-1234567890123-1234567890123-abcdef1234567890abcdef1234567890"
        spans = detector.detect(text)

        slack_spans = [s for s in spans if s.entity_type == 'SLACK_TOKEN']
        assert len(slack_spans) == 1
        assert "xoxp-" in slack_spans[0].text

    def test_slack_webhook_url(self, detector):
        """Detect Slack webhook URL."""
        text = "webhook: https://hooks.slack.com/services/T01234567/B01234567/abcdefghijklmnopqrstuvwxyz"
        spans = detector.detect(text)

        webhook_spans = [s for s in spans if s.entity_type == 'SLACK_WEBHOOK']
        assert len(webhook_spans) == 1


# =============================================================================
# STRIPE KEYS
# =============================================================================

class TestStripeDetection:
    """Tests for Stripe key detection."""

    @pytest.mark.parametrize("prefix,expected_type", [
        ("sk_live_", "STRIPE_KEY"),
        ("sk_test_", "STRIPE_KEY"),
        ("pk_live_", "STRIPE_KEY"),
        ("pk_test_", "STRIPE_KEY"),
        ("rk_live_", "STRIPE_KEY"),
        ("rk_test_", "STRIPE_KEY"),
    ])
    def test_stripe_key_prefixes(self, detector, prefix, expected_type):
        """Detect Stripe keys with all prefixes."""
        key = f"{prefix}{'a' * 24}"
        text = f"STRIPE_KEY={key}"
        spans = detector.detect(text)

        stripe_spans = [s for s in spans if s.entity_type == expected_type]
        assert len(stripe_spans) == 1
        assert stripe_spans[0].text == key

    def test_stripe_webhook_secret(self, detector):
        """Detect Stripe webhook secret."""
        text = "webhook_secret: whsec_12345678901234567890123456789012"
        spans = detector.detect(text)

        stripe_spans = [s for s in spans if s.entity_type == 'STRIPE_KEY']
        assert len(stripe_spans) == 1
        assert "whsec_" in stripe_spans[0].text

    def test_stripe_live_higher_confidence(self, detector):
        """Live Stripe keys should have higher confidence than test keys."""
        text_live = "STRIPE_SECRET=sk_live_abcdefghijklmnopqrstuvwx"
        text_test = "STRIPE_SECRET=sk_test_abcdefghijklmnopqrstuvwx"

        spans_live = detector.detect(text_live)
        spans_test = detector.detect(text_test)

        live_conf = spans_live[0].confidence
        test_conf = spans_test[0].confidence

        assert live_conf > test_conf  # Live keys more critical


# =============================================================================
# GOOGLE/FIREBASE KEYS
# =============================================================================

class TestGoogleDetection:
    """Tests for Google API key detection."""

    def test_google_api_key(self, detector):
        """Detect Google API key."""
        # AIza prefix + exactly 35 chars (alphanumeric, -, _)
        text = "GOOGLE_API_KEY=AIzaSyABCDEFghijklmnop_qrstuvw123456789"
        spans = detector.detect(text)

        google_spans = [s for s in spans if s.entity_type == 'GOOGLE_API_KEY']
        assert len(google_spans) == 1
        assert google_spans[0].text.startswith("AIza")

    def test_google_oauth_client_id(self, detector):
        """Detect Google OAuth client ID."""
        text = "client_id: 123456789012-abcdefghijklmnopqrstuvwxyz123456.apps.googleusercontent.com"
        spans = detector.detect(text)

        oauth_spans = [s for s in spans if s.entity_type == 'GOOGLE_OAUTH_ID']
        assert len(oauth_spans) == 1


# =============================================================================
# TWILIO CREDENTIALS
# =============================================================================

class TestTwilioDetection:
    """Tests for Twilio credential detection."""

    def test_twilio_account_sid(self, detector):
        """Detect Twilio Account SID."""
        text = "TWILIO_ACCOUNT_SID=AC1234567890abcdef1234567890abcdef"
        spans = detector.detect(text)

        twilio_spans = [s for s in spans if s.entity_type == 'TWILIO_ACCOUNT_SID']
        assert len(twilio_spans) == 1
        assert twilio_spans[0].text.startswith("AC")

    def test_twilio_api_key_sid(self, detector):
        """Detect Twilio API Key SID."""
        text = "api_key: SK1234567890abcdef1234567890abcdef"
        spans = detector.detect(text)

        key_spans = [s for s in spans if s.entity_type == 'TWILIO_KEY']
        assert len(key_spans) == 1

    def test_twilio_auth_token_contextual(self, detector):
        """Detect Twilio auth token with context."""
        text = 'twilio_token="1234567890abcdef1234567890abcdef"'
        spans = detector.detect(text)

        token_spans = [s for s in spans if s.entity_type == 'TWILIO_TOKEN']
        assert len(token_spans) == 1


# =============================================================================
# OTHER SERVICE TOKENS
# =============================================================================

class TestOtherServiceTokens:
    """Tests for various service token detection."""

    def test_sendgrid_api_key(self, detector):
        """Detect SendGrid API key."""
        # SG. + 22 chars + . + 43 chars pattern
        text = "SENDGRID_API_KEY=SG.1234567890abcdefghijkl.1234567890abcdefghijklmnopqrstuvwxyz_ABCDEF"
        spans = detector.detect(text)

        sg_spans = [s for s in spans if s.entity_type == 'SENDGRID_KEY']
        assert len(sg_spans) == 1
        assert sg_spans[0].text.startswith("SG.")

    def test_mailchimp_api_key(self, detector):
        """Detect Mailchimp API key."""
        text = "MAILCHIMP_API_KEY=1234567890abcdef1234567890abcdef-us1"
        spans = detector.detect(text)

        mc_spans = [s for s in spans if s.entity_type == 'MAILCHIMP_KEY']
        assert len(mc_spans) == 1

    def test_discord_bot_token(self, detector):
        """Detect Discord bot token."""
        # Discord tokens: base64(user_id).timestamp.hmac
        text = "DISCORD_TOKEN=MTIzNDU2Nzg5MDEyMzQ1Njc4.YabCde.abcdefghijklmnopqrstuvwxyz_"
        spans = detector.detect(text)

        discord_spans = [s for s in spans if s.entity_type == 'DISCORD_TOKEN']
        assert len(discord_spans) == 1

    def test_discord_webhook_url(self, detector):
        """Detect Discord webhook URL."""
        text = "webhook: https://discord.com/api/webhooks/123456789/abcdefghij-klmnop_QRSTUV"
        spans = detector.detect(text)

        webhook_spans = [s for s in spans if s.entity_type == 'DISCORD_WEBHOOK']
        assert len(webhook_spans) == 1

    def test_npm_token(self, detector):
        """Detect NPM access token."""
        text = "NPM_TOKEN=npm_1234567890abcdefghijklmnopqrstuvwxyz"
        spans = detector.detect(text)

        npm_spans = [s for s in spans if s.entity_type == 'NPM_TOKEN']
        assert len(npm_spans) == 1

    def test_pypi_token(self, detector):
        """Detect PyPI API token."""
        text = f"PYPI_TOKEN=pypi-{'a' * 50}"
        spans = detector.detect(text)

        pypi_spans = [s for s in spans if s.entity_type == 'PYPI_TOKEN']
        assert len(pypi_spans) == 1

    def test_shopify_tokens(self, detector):
        """Detect Shopify tokens."""
        text = """
        SHOPIFY_ACCESS_TOKEN=shpat_1234567890abcdef1234567890abcdef
        SHOPIFY_API_KEY=shpka_1234567890abcdef1234567890abcdef
        """
        spans = detector.detect(text)

        shopify_spans = [s for s in spans if 'SHOPIFY' in s.entity_type]
        assert len(shopify_spans) >= 2

    def test_square_tokens(self, detector):
        """Detect Square API tokens."""
        # sq0atp- prefix + 22 chars
        text = "SQUARE_ACCESS_TOKEN=sq0atp-1234567890abcdefghijkl"
        spans = detector.detect(text)

        square_spans = [s for s in spans if s.entity_type == 'SQUARE_TOKEN']
        assert len(square_spans) == 1

    def test_newrelic_api_key(self, detector):
        """Detect New Relic API key."""
        text = "NEWRELIC_API_KEY=NRAK-ABCDEFGHIJKLMNOPQRSTUVWXYZ1"
        spans = detector.detect(text)

        nr_spans = [s for s in spans if s.entity_type == 'NEWRELIC_KEY']
        assert len(nr_spans) == 1


# =============================================================================
# PRIVATE KEYS
# =============================================================================

class TestPrivateKeyDetection:
    """Tests for PEM private key detection."""

    def test_rsa_private_key_header(self, detector):
        """Detect RSA private key header."""
        text = """-----BEGIN RSA PRIVATE KEY-----
MIIEpAIBAAKCAQEA0Z3VS5JJcds3xfn/ygWyf8SG4GsT
-----END RSA PRIVATE KEY-----"""
        spans = detector.detect(text)

        pk_spans = [s for s in spans if s.entity_type == 'PRIVATE_KEY']
        assert len(pk_spans) >= 1

    def test_openssh_private_key(self, detector):
        """Detect OpenSSH private key."""
        text = "-----BEGIN OPENSSH PRIVATE KEY-----"
        spans = detector.detect(text)

        pk_spans = [s for s in spans if s.entity_type == 'PRIVATE_KEY']
        assert len(pk_spans) >= 1

    def test_pgp_private_key(self, detector):
        """Detect PGP private key."""
        text = "-----BEGIN PGP PRIVATE KEY BLOCK-----"
        spans = detector.detect(text)

        pk_spans = [s for s in spans if s.entity_type == 'PRIVATE_KEY']
        assert len(pk_spans) >= 1

    def test_ec_private_key(self, detector):
        """Detect EC private key."""
        text = "-----BEGIN EC PRIVATE KEY-----"
        spans = detector.detect(text)

        pk_spans = [s for s in spans if s.entity_type == 'PRIVATE_KEY']
        assert len(pk_spans) >= 1


# =============================================================================
# JWT TOKENS
# =============================================================================

class TestJWTDetection:
    """Tests for JWT detection with validation."""

    def test_valid_jwt(self, detector):
        """Detect valid JWT structure."""
        # Create a valid JWT structure (header.payload.signature)
        header = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').decode().rstrip('=')
        payload = base64.urlsafe_b64encode(b'{"sub":"1234567890","name":"John"}').decode().rstrip('=')
        signature = "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"

        jwt = f"{header}.{payload}.{signature}"
        text = f"Authorization: Bearer {jwt}"

        spans = detector.detect(text)

        jwt_spans = [s for s in spans if s.entity_type == 'JWT']
        assert len(jwt_spans) == 1
        assert jwt_spans[0].confidence >= 0.98

    def test_jwt_with_eyj_prefix(self, detector):
        """JWTs always start with eyJ (base64 of '{')."""
        text = "token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
        spans = detector.detect(text)

        jwt_spans = [s for s in spans if s.entity_type == 'JWT']
        assert len(jwt_spans) == 1

    def test_invalid_jwt_rejected(self, detector):
        """Invalid JWT structure should be rejected."""
        # Not a valid base64 in parts
        text = "token=notvalid.alsonotvalid.definitely_not"
        spans = detector.detect(text)

        jwt_spans = [s for s in spans if s.entity_type == 'JWT']
        assert len(jwt_spans) == 0


# =============================================================================
# AUTH HEADERS
# =============================================================================

class TestAuthHeaderDetection:
    """Tests for authentication header detection."""

    def test_basic_auth_header(self, detector):
        """Detect Basic auth header."""
        # Basic auth is base64(username:password)
        creds = base64.b64encode(b"admin:secretpassword").decode()
        text = f"Authorization: Basic {creds}"

        spans = detector.detect(text)

        basic_spans = [s for s in spans if s.entity_type == 'BASIC_AUTH']
        assert len(basic_spans) == 1

    def test_bearer_token(self, detector):
        """Detect Bearer token in auth context."""
        text = "Authorization: Bearer eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.signature"
        spans = detector.detect(text)

        # Should detect JWT or Bearer token (entity type is 'JWT' or 'BEARER_TOKEN')
        token_spans = [s for s in spans if s.entity_type in ('BEARER_TOKEN', 'JWT', 'API_KEY')]
        assert len(token_spans) >= 1, "Should detect Bearer/JWT token"


# =============================================================================
# DATABASE CONNECTION STRINGS
# =============================================================================

class TestDatabaseURLDetection:
    """Tests for database connection string detection."""

    def test_postgresql_url(self, detector):
        """Detect PostgreSQL connection string."""
        text = "DATABASE_URL=postgresql://user:password123@localhost:5432/mydb"
        spans = detector.detect(text)

        db_spans = [s for s in spans if s.entity_type == 'DATABASE_URL']
        assert len(db_spans) == 1
        assert "password123" in db_spans[0].text

    def test_mysql_url(self, detector):
        """Detect MySQL connection string."""
        text = "MYSQL_URL=mysql://root:secretpass@db.example.com:3306/production"
        spans = detector.detect(text)

        db_spans = [s for s in spans if s.entity_type == 'DATABASE_URL']
        assert len(db_spans) == 1

    def test_mongodb_url(self, detector):
        """Detect MongoDB connection string."""
        text = "MONGO_URI=mongodb+srv://admin:mongopass@cluster0.example.net/test"
        spans = detector.detect(text)

        db_spans = [s for s in spans if s.entity_type == 'DATABASE_URL']
        assert len(db_spans) == 1

    def test_redis_url(self, detector):
        """Detect Redis connection string."""
        text = "REDIS_URL=redis://default:redispassword@redis.example.com:6379"
        spans = detector.detect(text)

        db_spans = [s for s in spans if s.entity_type == 'DATABASE_URL']
        assert len(db_spans) == 1

    def test_sqlserver_connection_string(self, detector):
        """Detect SQL Server connection string."""
        text = "Server=db.example.com;Database=myDB;Password=supersecret123"
        spans = detector.detect(text)

        db_spans = [s for s in spans if s.entity_type == 'DATABASE_URL']
        assert len(db_spans) == 1


# =============================================================================
# AZURE CREDENTIALS
# =============================================================================

class TestAzureDetection:
    """Tests for Azure credential detection."""

    def test_azure_storage_key(self, detector):
        """Detect Azure storage account key."""
        key = base64.b64encode(b"x" * 64).decode()  # 88 char base64
        text = f'AccountKey={key}'
        spans = detector.detect(text)

        azure_spans = [s for s in spans if s.entity_type == 'AZURE_STORAGE_KEY']
        assert len(azure_spans) == 1

    def test_azure_connection_string(self, detector):
        """Detect Azure storage connection string."""
        key = base64.b64encode(b"x" * 64).decode()
        text = f"DefaultEndpointsProtocol=https;AccountName=myaccount;AccountKey={key}"
        spans = detector.detect(text)

        conn_spans = [s for s in spans if s.entity_type == 'AZURE_CONNECTION_STRING']
        assert len(conn_spans) == 1

    def test_azure_sas_token(self, detector):
        """Detect Azure SAS token."""
        text = "url: https://storage.blob.core.windows.net/container?sv=2021-06-08&ss=b&srt=co&sp=rwdlac&se=2023-12-31&sig=abcdefghijk%2Flmnop%3D"
        spans = detector.detect(text)

        sas_spans = [s for s in spans if s.entity_type == 'AZURE_SAS_TOKEN']
        assert len(sas_spans) == 1


# =============================================================================
# GENERIC SECRETS
# =============================================================================

class TestGenericSecretDetection:
    """Tests for generic secret pattern detection."""

    def test_password_in_config(self, detector):
        """Detect password in configuration."""
        text = 'password = "mysupersecretpassword123"'
        spans = detector.detect(text)

        pwd_spans = [s for s in spans if s.entity_type == 'PASSWORD']
        assert len(pwd_spans) == 1

    def test_api_key_generic(self, detector):
        """Detect generic API key pattern."""
        text = 'api_key = "abc123def456ghi789jkl012"'
        spans = detector.detect(text)

        key_spans = [s for s in spans if s.entity_type == 'API_KEY']
        assert len(key_spans) == 1

    def test_secret_in_config(self, detector):
        """Detect generic secret pattern."""
        text = 'secret="very_secret_value_12345"'
        spans = detector.detect(text)

        secret_spans = [s for s in spans if s.entity_type == 'SECRET']
        assert len(secret_spans) == 1


# =============================================================================
# DEDUPLICATION AND EDGE CASES
# =============================================================================

class TestDeduplicationAndEdgeCases:
    """Tests for deduplication and edge cases."""

    def test_no_duplicate_detections(self, detector):
        """Same credential shouldn't be detected multiple times at same position."""
        text = "AKIAIOSFODNN7EXAMPLE"
        spans = detector.detect(text)

        # Check no duplicates at same position
        positions = [(s.start, s.end) for s in spans]
        assert len(positions) == len(set(positions))

    def test_multiple_credentials_in_text(self, detector):
        """Detect multiple different credentials in same text."""
        # GitHub token: ghp_ + exactly 36 alphanumeric chars
        text = """
        AWS_ACCESS_KEY=AKIAIOSFODNN7EXAMPLE
        GITHUB_TOKEN=ghp_abcdefghijklmnopqrstuvwxyz1234567890
        STRIPE_KEY=sk_live_abcdefghijklmnopqrstuvwx
        """
        spans = detector.detect(text)

        types = {s.entity_type for s in spans}
        assert 'AWS_ACCESS_KEY' in types
        assert 'GITHUB_TOKEN' in types
        assert 'STRIPE_KEY' in types

    def test_empty_string(self, detector):
        """Handle empty string input."""
        spans = detector.detect("")
        assert spans == []

    def test_no_false_positives_common_text(self, detector):
        """Common text shouldn't trigger false positives."""
        text = """
        This is a normal document discussing AWS services.
        The patient had a secret admirer.
        API documentation is available online.
        """
        spans = detector.detect(text)

        # Should not detect regular words as secrets
        high_conf_spans = [s for s in spans if s.confidence > 0.9]
        assert len(high_conf_spans) == 0

    def test_detector_attributes(self, detector):
        """Verify detector has correct attributes."""
        assert detector.name == "secrets"
        assert hasattr(detector, 'tier')


# =============================================================================
# HEROKU DETECTION
# =============================================================================

class TestHerokuDetection:
    """Tests for Heroku API key detection."""

    def test_heroku_api_key(self, detector):
        """Detect Heroku API key with context."""
        text = 'HEROKU_API_KEY="12345678-1234-1234-1234-123456789012"'
        spans = detector.detect(text)

        heroku_spans = [s for s in spans if s.entity_type == 'HEROKU_KEY']
        assert len(heroku_spans) == 1


# =============================================================================
# DATADOG DETECTION
# =============================================================================

class TestDatadogDetection:
    """Tests for Datadog API key detection."""

    def test_datadog_api_key(self, detector):
        """Detect Datadog API key."""
        text = 'datadog_api_key="1234567890abcdef1234567890abcdef"'
        spans = detector.detect(text)

        dd_spans = [s for s in spans if s.entity_type == 'DATADOG_KEY']
        assert len(dd_spans) == 1
