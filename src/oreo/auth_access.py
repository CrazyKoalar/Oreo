"""
访问控制：当前为「口令 + HMAC 令牌」，后续可改为微信 OAuth / 邮箱验证码登录，
只需替换 issue_access_token / verify_access_token 的签发与校验逻辑，并保持 API 契约
（登录成功返回 access_token，受保护接口使用 Authorization: Bearer）。
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from typing import Any

# 临时白名单；接入微信/邮箱后可改为数据库或 IdP 校验
_ALLOWED_IDENTITIES: frozenset[str] = frozenset({"HYH", "LYL"})

_DEFAULT_DEV_SECRET = "oreo-dev-secret-change-in-production"


def _auth_secret() -> str:
    return os.getenv("OREO_AUTH_SECRET") or _DEFAULT_DEV_SECRET


def _b64url_decode(s: str) -> bytes:
    pad = "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode(s + pad)


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def issue_access_token(identity: str, ttl_sec: int | None = None) -> str | None:
    """身份合法则签发令牌；不合法返回 None（不向调用方透露允许值）。"""
    ident = identity.strip()
    if ident not in _ALLOWED_IDENTITIES:
        return None
    ttl = ttl_sec if ttl_sec is not None else int(os.getenv("OREO_AUTH_TTL_SEC", str(7 * 24 * 3600)))
    now = int(time.time())
    payload: dict[str, Any] = {"sub": ident, "iat": now, "exp": now + ttl}
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    sig = hmac.new(_auth_secret().encode("utf-8"), body, hashlib.sha256).digest()
    return _b64url_encode(body) + "." + _b64url_encode(sig)


def verify_access_token(token: str) -> str | None:
    """校验成功返回 subject（身份标识）；失败返回 None。"""
    if not token or "." not in token:
        return None
    body_b64, sig_b64 = token.split(".", 1)
    try:
        body = _b64url_decode(body_b64)
        sig = _b64url_decode(sig_b64)
    except (ValueError, OSError):
        return None
    expected = hmac.new(_auth_secret().encode("utf-8"), body, hashlib.sha256).digest()
    if not hmac.compare_digest(sig, expected):
        return None
    try:
        data = json.loads(body.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    sub = data.get("sub")
    exp = data.get("exp")
    if not isinstance(sub, str) or not isinstance(exp, (int, float)):
        return None
    if int(time.time()) > int(exp):
        return None
    return sub
