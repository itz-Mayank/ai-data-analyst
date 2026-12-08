"""Optional password gate. Enabled only when APP_PASSWORD is set (e.g. for a public deployment)."""

from __future__ import annotations

import hashlib
import hmac


def check_password(supplied: str, expected: str | None) -> bool:
    """Constant-time comparison; with no password configured, access is open."""
    if not expected:
        return True
    a = hashlib.sha256(supplied.encode("utf-8")).digest()
    b = hashlib.sha256(expected.encode("utf-8")).digest()
    return hmac.compare_digest(a, b)
