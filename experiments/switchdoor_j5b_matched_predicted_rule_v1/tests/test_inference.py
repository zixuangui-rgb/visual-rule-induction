from __future__ import annotations

from j5b_matched.inference import _redact


def test_redaction_preserves_usage_counts_but_hides_credentials() -> None:
    value = {
        "usage": {
            "input_tokens": 123,
            "prompt_tokens": 120,
        },
        "api_key": "api-value",
        "access_token": "access-value",
        "auth_token": "auth-value",
        "bearer_token": "bearer-value",
        "password": "password-value",
        "secret": "secret-value",
        "Authorization": "Bearer credential",
        "private_key": "private-value",
        "session_cookie": "cookie-value",
        "nested": {"api_key": "nested-api-value"},
    }
    redacted = _redact(value)

    assert redacted["usage"] == {
        "input_tokens": 123,
        "prompt_tokens": 120,
    }
    for key in (
        "api_key",
        "access_token",
        "auth_token",
        "bearer_token",
        "password",
        "secret",
        "Authorization",
        "private_key",
        "session_cookie",
    ):
        assert redacted[key] == "<redacted>"
    assert redacted["nested"]["api_key"] == "<redacted>"
