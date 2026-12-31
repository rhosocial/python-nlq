# src/rhosocial/nlq/app/__init__.py

"""Application layer: agentplane ActionSpecs, REST/MCP shells and the manifest."""

from __future__ import annotations

from .actions import (
    ConnectionsListAction,
    ConnectionsRegisterAction,
    ExecutionsGetAction,
    JobsCancelAction,
    JobsStatusAction,
    JobsSubmitAction,
    QueryInvokeAction,
    SemanticsActivateAction,
    SemanticsDescribeAction,
    SemanticsResolveAction,
    SemanticsReviewAction,
    SemanticsSuggestAction,
    StorageBackedAction,
)
from .application import NlqApp, NlqApplication
from .config import NlqConfig
from .errors import NlqErrorMapper, NlqWireCode, WireRefusal
from .manifest import DoctorCheck, DoctorReport, ManifestDoctor, NlqManifest
from .scopes import NlqScopes

__all__ = [
    "ConnectionsListAction",
    "ConnectionsRegisterAction",
    "DoctorCheck",
    "DoctorReport",
    "ExecutionsGetAction",
    "JobsCancelAction",
    "JobsStatusAction",
    "JobsSubmitAction",
    "ManifestDoctor",
    "NlqApp",
    "NlqApplication",
    "NlqConfig",
    "NlqErrorMapper",
    "NlqManifest",
    "NlqScopes",
    "NlqWireCode",
    "QueryInvokeAction",
    "SemanticsActivateAction",
    "SemanticsDescribeAction",
    "SemanticsResolveAction",
    "SemanticsReviewAction",
    "SemanticsSuggestAction",
    "StorageBackedAction",
    "WireRefusal",
]
