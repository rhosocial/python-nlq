# src/rhosocial/nlq/app/scopes.py

"""The permission vocabulary this application declares."""

from __future__ import annotations


class NlqScopes:
    """Stable ``<app>.<resource>:<action>`` permissions of the NLQ service."""

    APP_ID = "nlq"
    QUERY_INVOKE = "nlq.query:invoke"
    CONNECTIONS_ADMIN = "nlq.connections:admin"
    EXECUTIONS_READ = "nlq.executions:read"
    JOBS_SUBMIT = "nlq.jobs:submit"
    JOBS_READ = "nlq.jobs:read"
    JOBS_CANCEL = "nlq.jobs:cancel"
    #: Cross-principal job visibility and cancellation; never implied by read.
    JOBS_ADMIN = "nlq.jobs:admin"
    #: Read the active semantic catalog and resolve values through it.
    SEMANTICS_READ = "nlq.semantics:read"
    #: Suggest, review and activate semantic catalog versions.
    SEMANTICS_ADMIN = "nlq.semantics:admin"
    #: Read retained result rows (the scope a delegated link may carry).
    RESULTS_READ = "nlq.results:read"
    #: Create, list and revoke delegated links.
    DELEGATED_CREATE = "nlq.delegated:create"
    #: Manage any principal's delegated links; never implied by create.
    DELEGATED_ADMIN = "nlq.delegated:admin"

    ALL = (
        QUERY_INVOKE,
        CONNECTIONS_ADMIN,
        EXECUTIONS_READ,
        JOBS_SUBMIT,
        JOBS_READ,
        JOBS_CANCEL,
        JOBS_ADMIN,
        SEMANTICS_READ,
        SEMANTICS_ADMIN,
        RESULTS_READ,
        DELEGATED_CREATE,
        DELEGATED_ADMIN,
    )
