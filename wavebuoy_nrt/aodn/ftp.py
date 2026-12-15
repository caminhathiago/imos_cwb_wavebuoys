"""FTPS client for the AODN netCDF push (TLS set-up as production wavebuoy_nrt/ftp/ftp.py,
which stays unchanged until switchover).

Servers (.env):
  aodn   FTP_HOST / FTP_USER / FTP_PASSWORD                 (AODN incoming)
  test   FTP_HOST_TEST / FTP_USER_TEST / FTP_PASSWORD_TEST  (parallel run)
``AODN_FTP_TARGET`` selects one (default ``test``); ``AODN_FTP_DIR`` overrides the remote
folder (default ``wave`` on AODN, as production; ``pushed`` on the test server).
"""

from __future__ import annotations

import ftplib
import io
import os
import ssl

TARGET_ENV = "AODN_FTP_TARGET"
DIR_ENV = "AODN_FTP_DIR"
DEFAULT_TARGET = "test"
DEFAULT_DIR = {"aodn": "wave", "test": "pushed"}  # remote folder per server
_CREDENTIALS = {
    "aodn": ("FTP_HOST", "FTP_USER", "FTP_PASSWORD"),
    "test": ("FTP_HOST_TEST", "FTP_USER_TEST", "FTP_PASSWORD_TEST"),
}


class _FTP_TLS(ftplib.FTP_TLS):
    """Explicit FTPS with the TLS session re-used on the data connection (as production)."""

    def ntransfercmd(self, cmd, rest=None):
        conn, size = ftplib.FTP.ntransfercmd(self, cmd, rest)

        if self._prot_p:
            conn = self.context.wrap_socket(
                conn, server_hostname=self.host, session=self.sock.session
            )

        return conn, size


def target() -> str:
    t = (os.getenv(TARGET_ENV) or DEFAULT_TARGET).strip().lower()

    if t not in _CREDENTIALS:
        raise ValueError(f"{TARGET_ENV}={t!r}: expected one of {sorted(_CREDENTIALS)}")

    return t


def remote_dir(which: str | None = None) -> str:
    return (os.getenv(DIR_ENV) or DEFAULT_DIR[which or target()]).strip().strip("/")


class AodnFtp:
    """Connected, logged-in FTPS session in the remote folder (use as a context manager)."""

    def __init__(self, which: str | None = None, timeout: int = 60):
        self.target = which or target()
        names = _CREDENTIALS[self.target]
        host, user, password = (os.getenv(n) for n in names)
        missing = [n for n, v in zip(names, (host, user, password)) if not v]

        if missing:
            raise EnvironmentError(
                f"FTP credentials not set in .env: {', '.join(missing)}"
            )

        self.host = host
        context = ssl.create_default_context()
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        self.ftp = _FTP_TLS(timeout=timeout, context=context)
        self.ftp.connect(host=host, port=21)
        self.ftp.auth()
        self.ftp.login(user, password)
        self.ftp.prot_p()
        self.dir = remote_dir(self.target)

        if self.dir:
            self.ftp.cwd(self.dir)

    def __enter__(self) -> "AodnFtp":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def put(self, name: str, data: bytes) -> int | None:
        """Upload ``data`` as ``name``; returns the size the server reports (checked by the
        caller), or None when the upload completed but the file is already gone (SIZE answers
        550: AODN's incoming folder is watched and files are picked up within seconds).
        A failed upload, or any other SIZE error, raises."""
        self.ftp.storbinary(f"STOR {name}", io.BytesIO(data))  # raises unless 2xx

        try:
            return int(self.ftp.size(name))
        except ftplib.error_perm as e:
            if str(e).startswith("550"):
                return None

            raise

    def close(self) -> None:
        try:
            self.ftp.quit()
        except Exception:
            self.ftp.close()
