# src/rhosocial/nlq/storage/__init__.py

"""Storage: the credential cipher, the one piece here that is not a model.

Once the records, their repositories and the dialect declarations moved under
:mod:`rhosocial.nlq.models`, what remains is the AES-256-GCM cipher for stored
connection credentials and retained results -- cryptography over bytes, with
no database object of its own.
"""

from __future__ import annotations

from .cipher import CredentialCipher

__all__ = ["CredentialCipher"]
