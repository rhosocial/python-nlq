# src/rhosocial/nlq/app/scopes.py

"""The permission vocabulary this application declares."""

from __future__ import annotations


class NlqScopes:
    """Stable ``<app>.<resource>:<action>`` permissions of the NLQ service."""

    APP_ID = "nlq"
    QUERY_INVOKE = "nlq.query:invoke"
    CONNECTIONS_ADMIN = "nlq.connections:admin"
    EXECUTIONS_READ = "nlq.executions:read"

    ALL = (
        QUERY_INVOKE,
        CONNECTIONS_ADMIN,
        EXECUTIONS_READ,
    )
