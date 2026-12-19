# src/rhosocial/nlq/storage/cipher.py

"""AES-256-GCM for stored connection credentials and retained results.

The deployment master key (``NLQ_MASTER_KEY``) is a ``SecretStr`` of at least
32 characters and never enters the database. The AES key is
``SHA-256(namespace || master key)``: a one-way derivation with its own
namespace, so this key can never decrypt anything the LLM center encrypted and
vice versa.

Each envelope is ``v1:<base64url(nonce || ciphertext)>`` and its AAD binds it to
the connection name, so a ciphertext cannot be moved to another row: pasting
one connection's credential onto another fails authentication instead of
silently using the wrong secret. Governed result retention reuses the same key
with an AAD bound to the execution id instead.
"""

from __future__ import annotations

import base64
import hashlib
import os
from typing import Any

from pydantic import SecretStr

from ..contracts.errors import CredentialCipherUnavailableError

#: AES-256 needs exactly this many key bytes.
KEY_BYTES = 32
#: GCM standard nonce length.
NONCE_BYTES = 12


class CredentialCipher:
    """AES-256-GCM keyed by the deployment master key."""

    NAMESPACE = "python-nlq/credentials/v1"
    VERSION = "v1"
    MIN_KEY_LENGTH = 32
    SEPARATOR = ":"

    def __init__(self, master_key: SecretStr) -> None:
        material = master_key.get_secret_value().encode("utf-8")
        if len(material) < self.MIN_KEY_LENGTH:
            raise ValueError(f"the master key must be at least {self.MIN_KEY_LENGTH} characters")
        self._key = hashlib.sha256(self.NAMESPACE.encode("ascii") + b"\x00" + material).digest()

    @property
    def version(self) -> str:
        """The envelope version this cipher writes."""
        return self.VERSION

    @classmethod
    def from_secret(cls, master_key: SecretStr) -> CredentialCipher | None:
        """The cipher for a configured key, or ``None`` when no key is set.

        An invalid (too short) key raises: a deployment that set a key must
        have set a valid one, and silently ignoring it would store secrets
        unprotected.
        """
        if not master_key.get_secret_value():
            return None
        return cls(master_key)

    @classmethod
    def aad(cls, connection_name: str) -> bytes:
        """Bind an envelope to the connection it belongs to."""
        return f"{cls.NAMESPACE}:connection:{connection_name}".encode()

    @staticmethod
    def engine(key: bytes) -> Any:
        """The AEAD implementation; imported only when a credential is used."""
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        except ImportError as exc:  # pragma: no cover - depends on the install
            raise CredentialCipherUnavailableError(
                "credential encryption requires the 'cryptography' package"
            ) from exc
        return AESGCM(key)

    def encrypt(self, plaintext: str, *, connection_name: str) -> str:
        """The storable envelope of one credential (never logged)."""
        return self.encrypt_with_aad(plaintext, aad=self.aad(connection_name))

    def decrypt(self, token: str, *, connection_name: str) -> str:
        """The plaintext of one envelope; a bad envelope is fail-closed."""
        return self.decrypt_with_aad(token, aad=self.aad(connection_name))

    def encrypt_with_aad(self, plaintext: str, *, aad: bytes) -> str:
        """The storable envelope of one payload bound to arbitrary AAD.

        Used by governed retention, whose envelope is bound to the execution
        id instead of a connection name; the credential path stays
        :meth:`encrypt`.
        """
        nonce = os.urandom(NONCE_BYTES)
        sealed = self.engine(self._key).encrypt(
            nonce,
            plaintext.encode("utf-8"),
            aad,
        )
        encoded = base64.urlsafe_b64encode(nonce + sealed).decode("ascii")
        return f"{self.VERSION}{self.SEPARATOR}{encoded}"

    def decrypt_with_aad(self, token: str, *, aad: bytes) -> str:
        """The plaintext of one envelope under *aad*; failures are fail-closed."""
        version, _, encoded = token.partition(self.SEPARATOR)
        if version != self.VERSION or not encoded:
            raise CredentialCipherUnavailableError(
                "the stored credential cannot be decrypted",
                details={"reason": "unknown_envelope"},
            )
        try:
            raw = base64.urlsafe_b64decode(encoded.encode("ascii"))
            nonce, sealed = raw[:NONCE_BYTES], raw[NONCE_BYTES:]
            plaintext: bytes = self.engine(self._key).decrypt(
                nonce,
                sealed,
                aad,
            )
        except CredentialCipherUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001 - every AEAD failure is one class
            raise CredentialCipherUnavailableError(
                "the stored credential cannot be decrypted",
                details={"reason": "authentication_failed"},
            ) from exc
        return plaintext.decode("utf-8")
