"""Test / production environment: layered .env files.

    .env               shared settings and secrets (+ AUSWAVES_ENV = the machine's default)
    .env.<env>         only what differs per environment (test / prod); overrides .env

The environment is ``--env test|prod`` on the command line, else AUSWAVES_ENV (process
environment, then .env). Precedence: process environment > .env.<env> > .env -- a value the
process already had (e.g. ``set AUSWAVES_PREFIX=... && python ...``) is never replaced, but a
value that only came from .env (some modules call load_dotenv() themselves) is.

No AUSWAVES_ENV and no --env: only .env is read, exactly as before the split.

Safety (refuses to run, so a mistake fails loudly instead of touching production):
  test   AUSWAVES_AWS_S3_PREFIX must not be the production prefix (auswaves/) and
         AODN_FTP_TARGET must not be aodn.

load_environment() runs once, on the first import of the wavebuoy_nrt package.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import dotenv_values

ENV_VAR = "AUSWAVES_ENV"
ENVIRONMENTS = ("test", "prod")
PROD_PREFIX = "auswaves/"
REPO_DIR = Path(__file__).resolve().parents[2]

_loaded: dict | None = None


def _from_argv(argv: list[str]) -> str | None:
    """--env X / --env=X on the command line (read before argparse runs)."""
    for i, a in enumerate(argv):
        if a == "--env" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--env="):
            return a.split("=", 1)[1]
    return None


def _clean(values: dict) -> dict:
    return {k: v for k, v in values.items() if v is not None}


def check(env: str | None) -> None:
    """Refuse a test run that points at production."""
    if env != "test":
        return
    prefix = (os.getenv("AUSWAVES_AWS_S3_PREFIX") or "").strip().strip("/") + "/"
    if prefix == PROD_PREFIX:
        raise EnvironmentError(
            f"{ENV_VAR}=test but AUSWAVES_AWS_S3_PREFIX={prefix!r} is production "
            "(fix .env.test or the process environment)"
        )
    if (os.getenv("AODN_FTP_TARGET") or "test").strip().lower() == "aodn":
        raise EnvironmentError(
            f"{ENV_VAR}=test but AODN_FTP_TARGET=aodn (production AODN server)"
        )


def load_environment(argv: list[str] | None = None, repo_dir: Path = REPO_DIR) -> dict:
    """Load .env + .env.<env> into os.environ (see module doc); returns a description."""
    global _loaded
    if _loaded is not None:
        return _loaded

    if os.getenv("PYTHON_DOTENV_DISABLED", "").strip().lower() in ("1", "true", "yes"):
        # e.g. the AusWaves Admin .exe: settings come only from its own env file
        _loaded = {"environment": "dotenv disabled", "files": []}
        return _loaded

    base_file = repo_dir / ".env"
    base = _clean(dotenv_values(base_file)) if base_file.exists() else {}
    # process values that did not come from .env (a load_dotenv() before us copies .env)
    process = {k for k, v in os.environ.items() if base.get(k) != v}

    env = _from_argv(sys.argv if argv is None else argv)
    if env is None:
        env = os.environ.get(ENV_VAR) if ENV_VAR in process else base.get(ENV_VAR)
    env = (env or "").strip().lower() or None

    if env is not None and env not in ENVIRONMENTS:
        raise EnvironmentError(f"{ENV_VAR}={env!r}: expected one of {ENVIRONMENTS}")

    overlay_file = repo_dir / f".env.{env}" if env else None
    overlay = (
        _clean(dotenv_values(overlay_file))
        if overlay_file is not None and overlay_file.exists()
        else {}
    )

    for key, value in {**base, **overlay}.items():
        if key not in process:
            os.environ[key] = value
    if env:
        os.environ[ENV_VAR] = env

    check(env)
    files = [f.name for f in (base_file, overlay_file) if f is not None and f.exists()]
    _loaded = {"environment": env or "default (.env only)", "files": files}

    return _loaded


def describe() -> str:
    """One line for run headers, e.g. 'test (.env + .env.test)'."""
    info = load_environment()
    return f"{info['environment']} ({' + '.join(info['files']) or 'no .env file'})"
