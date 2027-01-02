"""Research-only, server-controlled action confirmation ledger.

No model imports, network calls or commerce operations.
The caller must establish trusted identity independently.
"""

from contextlib import closing
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import time


VERSION = "action-confirmation-v0.1"

SUPPORTED_ACTIONS = frozenset({
    "order_status",
    "cancellation_eligibility",
})


def require_research_mode():
    if os.getenv("APP_ENV", "").strip().lower() == "production":
        raise RuntimeError(
            "Research confirmation ledger forbidden in production"
        )


@dataclass(frozen=True)
class ActionBinding:

    tenant_id: str
    customer_id: str
    conversation_id: str
    case_id: str
    action: str
    resource_id: str
    request_sha256: str
    plan_sha256: str

    def __post_init__(self):

        for name, value in asdict(self).items():

            if (
                type(value) is not str
                or not value
                or value != value.strip()
            ):
                raise ValueError(f"Invalid binding: {name}")

        if self.action not in SUPPORTED_ACTIONS:
            raise ValueError("Unsupported confirmation action")

        for value in (
            self.request_sha256,
            self.plan_sha256,
        ):
            if re.fullmatch(r"[0-9a-f]{64}", value) is None:
                raise ValueError("Invalid SHA256 fingerprint")

    def canonical(self):

        return json.dumps(
            asdict(self),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )


def token_hash(token):

    if (
        type(token) is not str
        or re.fullmatch(r"[A-Za-z0-9_-]{43}", token) is None
    ):
        raise ValueError("Malformed confirmation token")

    return hashlib.sha256(
        token.encode("ascii")
    ).hexdigest()


def canonical_binding(binding):

    if type(binding) is not ActionBinding:
        raise ValueError("Invalid action binding")

    # Revalidate fields rather than trusting construction alone.
    return ActionBinding(
        **asdict(binding)
    ).canonical()


class ConfirmationLedger:

    def __init__(self, path):

        require_research_mode()

        self.path = Path(path).resolve()

        if not self.path.is_file():
            raise FileNotFoundError(self.path)

    @classmethod
    def create(cls, path):

        require_research_mode()

        path = Path(path)

        # Never initialize over an existing file.
        with path.open("xb"):
            pass

        with closing(sqlite3.connect(path)) as connection:

            with connection:

                connection.execute("""
                    CREATE TABLE action_confirmations (
                        token_sha256 TEXT PRIMARY KEY,
                        binding TEXT NOT NULL,
                        state TEXT NOT NULL CHECK (
                            state IN (
                                'pending',
                                'confirmed',
                                'consumed',
                                'revoked'
                            )
                        ),
                        created_at REAL NOT NULL,
                        expires_at REAL NOT NULL,
                        confirmed_at REAL,
                        consumed_at REAL
                    )
                """)

        return cls(path)

    def _connect(self):

        require_research_mode()

        # mode=rw prevents accidental database recreation.
        return sqlite3.connect(
            self.path.as_uri() + "?mode=rw",
            uri=True,
            timeout=5,
        )

    def create_pending(
        self,
        binding,
        *,
        ttl_seconds=120,
    ):

        serialized = canonical_binding(binding)

        if (
            type(ttl_seconds) is not int
            or not 1 <= ttl_seconds <= 300
        ):
            raise ValueError("Invalid confirmation lifetime")

        token = secrets.token_urlsafe(32)

        with closing(self._connect()) as connection:

            with connection:

                connection.execute("BEGIN IMMEDIATE")

                now = time.time()

                connection.execute("""
                    INSERT INTO action_confirmations (
                        token_sha256,
                        binding,
                        state,
                        created_at,
                        expires_at
                    )
                    VALUES (?, ?, 'pending', ?, ?)
                """, (
                    token_hash(token),
                    serialized,
                    now,
                    now + ttl_seconds,
                ))

        return token

    def confirm(self, token, binding):

        """Trusted application confirmation event only."""

        return self._transition(
            token,
            binding,
            previous="pending",
            next_state="confirmed",
        )

    def consume(self, token, binding):

        """Atomically claim a previously confirmed action."""

        return self._transition(
            token,
            binding,
            previous="confirmed",
            next_state="consumed",
        )

    def revoke(self, token, binding):

        try:
            digest = token_hash(token)
            serialized = canonical_binding(binding)
        except (ValueError, TypeError):
            return False

        with closing(self._connect()) as connection:

            with connection:

                connection.execute("BEGIN IMMEDIATE")

                cursor = connection.execute("""
                    UPDATE action_confirmations
                    SET state = 'revoked'
                    WHERE token_sha256 = ?
                      AND binding = ?
                      AND state IN ('pending', 'confirmed')
                """, (digest, serialized))

                return cursor.rowcount == 1

    def _transition(
        self,
        token,
        binding,
        *,
        previous,
        next_state,
    ):

        try:
            digest = token_hash(token)
            serialized = canonical_binding(binding)
        except (ValueError, TypeError):
            return False

        with closing(self._connect()) as connection:

            with connection:

                connection.execute("BEGIN IMMEDIATE")

                now = time.time()

                if next_state == "confirmed":

                    cursor = connection.execute("""
                        UPDATE action_confirmations
                        SET state = 'confirmed',
                            confirmed_at = ?
                        WHERE token_sha256 = ?
                          AND binding = ?
                          AND state = ?
                          AND expires_at > ?
                    """, (
                        now,
                        digest,
                        serialized,
                        previous,
                        now,
                    ))

                elif next_state == "consumed":

                    cursor = connection.execute("""
                        UPDATE action_confirmations
                        SET state = 'consumed',
                            consumed_at = ?
                        WHERE token_sha256 = ?
                          AND binding = ?
                          AND state = ?
                          AND expires_at > ?
                    """, (
                        now,
                        digest,
                        serialized,
                        previous,
                        now,
                    ))

                else:
                    raise ValueError("Unsupported transition")

                return cursor.rowcount == 1