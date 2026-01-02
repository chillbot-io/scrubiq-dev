# Chief Resident Security Documentation

This document describes security features, known limitations, and recommendations for secure deployment.

## Security Architecture

### Encryption

Chief Resident uses a two-tier key hierarchy:

- **KEK (Key Encryption Key)**: Derived from user PIN using Scrypt (n=32768, r=8, p=1)
- **DEK (Data Encryption Key)**: Random 256-bit key encrypted by KEK
- **Data Encryption**: AES-256-GCM with unique nonces per encryption

This design enables:
- Key rotation without re-encrypting all data
- PIN change without re-encrypting DEKs
- Fast unlock after initial key derivation

### Database Security

- SQLite with SQLCipher encryption (256-bit AES)
- WAL mode for crash safety
- Foreign key constraints enforced
- Parameterized queries throughout (SQL injection resistant)

### Audit Logging

- Hash-chained log entries (tamper-evident)
- Session activities tracked with timestamps
- PHI values never logged (only hashes/counts)
- Retention management per HIPAA requirements

## Known Limitations

### 1. Python Memory Security (HIGH-03)

**Issue**: Cryptographic key material exists in multiple memory locations due to Python's design.

**Details**:
- The `bytearray` we control can be zeroed via `lock()`/`destroy()`
- The `bytes` copy passed to cryptography library is immutable
- Internal state in AESGCM objects cannot be directly cleared
- Python's GC doesn't guarantee timely collection of sensitive data

**Mitigation**:
- Keys are zeroed when possible via `lock()` and `destroy()` methods
- Session timeout automatically locks after inactivity
- For maximum security, consider the planned Rust backend

**Recommendation**: 
- Call `lock()` when stepping away from the application
- For high-security deployments, use full-disk encryption on the host
- Consider deploying in an encrypted memory enclave

### 2. Single-User Design (HIGH-05)

**Issue**: Conversations are not scoped to individual users/sessions.

**Details**:
- Conversations persist across app restarts and re-authentication
- All conversations are accessible once the vault is unlocked
- This is intentional for the local-first, single-user desktop app

**Mitigation**:
- The encryption key protects all data at rest
- PIN required to access any conversations
- Audit log tracks all access

**Recommendation**:
- Do NOT use in multi-user environments without additional access controls
- For multi-user deployments, implement per-user vaults
- Consider separate database files per user

### 3. API Key Storage (MED-01)

**Issue**: LLM API keys are read from environment variables.

**Details**:
- `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` environment variables
- Environment variables can leak via `/proc/[pid]/environ`, error messages, or child processes

**Recommendation**:
- Use environment variable injection from secrets manager (e.g., HashiCorp Vault)
- In Docker, use secrets management rather than `-e` flags
- Consider implementing encrypted key storage in vault database (future enhancement)

### 4. TLS Certificate Pinning (MED-04)

**Issue**: LLM API calls use default HTTPS without certificate pinning.

**Details**:
- An attacker with CA access could MITM requests to Anthropic/OpenAI
- This requires compromising the system's certificate store

**Recommendation**:
- For high-security deployments, implement certificate pinning
- Use network-level controls (firewall, proxy) to restrict egress
- Monitor for unexpected certificate changes

## Security Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `TRUST_PROXY` | Trust X-Forwarded-For headers | `false` |
| `TRUSTED_PROXY_IPS` | Comma-separated list of proxy IPs | (empty) |
| `CORS_ORIGINS` | Allowed CORS origins | localhost only |
| `MAX_REQUEST_SIZE_MB` | Maximum request body size | 10 |

### Rate Limiting

- Unlock endpoint: 5 attempts per minute per IP
- Exponential backoff on lockout (15min → 30min → 60min → 24hr max)
- IP detection ignores X-Forwarded-For unless explicitly trusted

### CSRF Protection

- Origin header validation on state-changing requests
- Only localhost origins allowed by default
- Configure `CORS_ORIGINS` for production deployments

## Deployment Recommendations

### Production Checklist

1. **Enable HTTPS** - Use TLS termination at load balancer or reverse proxy
2. **Set strong PIN** - Minimum 6 digits, no patterns like 123456
3. **Configure CORS** - Restrict to known origins
4. **Set proxy trust** - Only if behind trusted reverse proxy
5. **Enable audit log rotation** - Prevent unbounded growth
6. **Use secrets management** - Don't hardcode API keys
7. **Enable disk encryption** - Protect data at rest
8. **Restrict network egress** - Only allow required API endpoints

### Docker Security

```dockerfile
# Run as non-root user
USER chief-resident

# Read-only root filesystem
--read-only

# Drop capabilities
--cap-drop=ALL

# No new privileges
--security-opt=no-new-privileges
```

### Network Security

Restrict outbound connections to:
- `api.anthropic.com:443` (Anthropic API)
- `api.openai.com:443` (OpenAI API)

## Incident Response

### Suspected PHI Breach

1. **Immediately lock** the session via `/api/lock` or PIN timeout
2. **Preserve audit logs** - Export before any system changes
3. **Verify hash chain** - Check for tampering via audit verification endpoint
4. **Review access logs** - Check for unauthorized access patterns
5. **Rotate credentials** - Change PIN, regenerate API keys

### Key Compromise

If PIN is suspected compromised:

1. Lock the session
2. Export any required data
3. Delete the database file
4. Re-create with new PIN
5. Re-import data if needed

## Compliance Notes

### HIPAA Technical Safeguards

| Requirement | Implementation |
|-------------|----------------|
| Access Control | PIN authentication, session timeout |
| Audit Controls | Hash-chained audit log, tamper detection |
| Integrity Controls | AES-GCM authenticated encryption |
| Transmission Security | HTTPS for API calls, local processing |

### Data Retention

- Audit logs retained per HIPAA (6 years default)
- PHI tokens encrypted with conversation-scoped keys
- Conversation deletion removes associated tokens

## Contact

For security issues, please email: security@[your-domain].com

Do NOT open public GitHub issues for security vulnerabilities.
