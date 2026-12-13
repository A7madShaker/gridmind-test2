"""
Single entry point for every environment (Railway, Docker, on-premises).

Reads PORT / WEB_CONCURRENCY from the environment in Python, so it does not depend
on a shell expanding "$PORT" (Railway runs start commands without a shell, which
passed the literal text "$PORT" to uvicorn).
"""
import os

import uvicorn


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise SystemExit(f"{name} must be an integer, got {raw!r}")


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=_int_env("PORT", 8000),
        workers=_int_env("WEB_CONCURRENCY", 2),
        proxy_headers=True,
        forwarded_allow_ips="*",
    )
