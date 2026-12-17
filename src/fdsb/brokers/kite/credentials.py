"""Kite Connect credentials from environment variables only.

KITE_API_KEY       app key (required)
KITE_API_SECRET    app secret (only needed to exchange a request_token)
KITE_ACCESS_TOKEN  session token for API / WebSocket calls (expires 6 AM next day)

Values are never printed: ``repr``/``str`` show only whether each is set.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace

ENV_KEY, ENV_SECRET, ENV_TOKEN = "KITE_API_KEY", "KITE_API_SECRET", "KITE_ACCESS_TOKEN"


class KiteAuthError(RuntimeError):
    pass


@dataclass(frozen=True, repr=False)
class KiteCredentials:
    api_key: str
    api_secret: str | None = None
    access_token: str | None = None

    @classmethod
    def from_env(cls, require_token=True, environ=None) -> "KiteCredentials":
        env = os.environ if environ is None else environ
        key, secret, token = env.get(ENV_KEY), env.get(ENV_SECRET), env.get(ENV_TOKEN)
        missing = [n for n, v in ((ENV_KEY, key), (ENV_TOKEN, token if require_token else "x")) if not v]
        if missing:
            raise KiteAuthError(f"missing environment variable(s): {', '.join(missing)}. "
                                "Set them in your shell (see docs/KITE_SETUP.md); they are never stored in code.")
        return cls(key, secret or None, token or None)

    def with_access_token(self, token: str) -> "KiteCredentials":
        return replace(self, access_token=token)

    def __repr__(self):
        s = lambda v: "set" if v else "missing"  # noqa: E731
        return f"KiteCredentials(api_key={s(self.api_key)}, api_secret={s(self.api_secret)}, access_token={s(self.access_token)})"

    __str__ = __repr__
