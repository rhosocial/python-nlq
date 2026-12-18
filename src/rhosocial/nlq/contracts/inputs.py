# src/rhosocial/nlq/contracts/inputs.py

"""Protocol-neutral input parsing shared by the public request models.

Agentplane's Pydantic input base turns a validation failure into the framework's
semantic ``ValidationError`` (which every shell maps to its own protocol status)
and exposes the JSON schema MCP and CLI generation read. This module only adds
the ``coerce`` convenience the actions use: accept an already-parsed instance or
raw mapping data.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypeVar

from pydantic import ConfigDict
from rhosocial.agentplane.errors import ValidationError
from rhosocial.agentplane.extras.pydantic import PydanticInput

InputT = TypeVar("InputT", bound="NlqInput")


class NlqInput(PydanticInput):
    """Base of public request models: strict fields, normalized parse errors."""

    model_config = ConfigDict(extra="forbid")

    @classmethod
    def coerce(cls: type[InputT], value: Any) -> InputT:
        """Accept an already-parsed instance or parse raw mapping data."""
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            parsed = cls.from_protocol_data(value)
            return parsed if isinstance(parsed, cls) else cls.model_validate(parsed)
        raise ValidationError(
            f"{cls.__name__} input must be a mapping or an instance",
            details={"type": type(value).__name__},
        )
