# src/rhosocial/nlq/app/providers/llm_center.py

"""The llm-center adapter of NLQ's model-completion Port, over REST.

NLQ calls llm-center as one application calls another: through the public
caller client of its REST surface (:class:`AsyncLlmCenterClient`), carrying the
caller's own access token. It never imports the center's service layer or its
in-process provider registry -- the wire contracts and the client are the
public surface, and the credential is the principal (no user id is ever an
argument).

The settings are typed: base URL, an injected ``SecretStr`` credential, a
finite timeout and a bound on the answer size. The credential is held only by
the client and never enters an error, a detail or a log line. Every upstream
failure is translated into NLQ's error vocabulary, so a caller sees the same
refusals whatever deployment answered.
"""

from __future__ import annotations

import asyncio
import time

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError
from rhosocial.llm_center.client import (
    AsyncLlmCenterClient,
    LlmCenterClientError,
    LlmCenterForbiddenError,
    LlmCenterHttpError,
    LlmCenterProtocolError,
    LlmCenterRateLimitedError,
    LlmCenterRequestError,
    LlmCenterServerError,
    LlmCenterTimeoutError,
    LlmCenterTransportError,
    LlmCenterUnauthorizedError,
)
from rhosocial.llm_center.contracts.models import ChatRequest as LlmCenterChatRequest
from rhosocial.llm_center.contracts.models import ChatResponse as LlmCenterChatResponse
from rhosocial.llm_center.contracts.models import Message, TextPart

from ...contracts.completion import (
    AsyncChatPort,
    ChatBinding,
    ChatCatalog,
    ChatCompletion,
    ChatCompletionRequest,
    ChatCost,
    ChatPort,
    ChatUsage,
)
from ...contracts.errors import (
    ModelRequestRejectedError,
    ModelUnavailableError,
    NlqError,
    QueryGenerationFailedError,
)
from ..config import NlqConfig


class LlmCenterChatSettings(BaseModel):
    """Typed connection settings of one llm-center REST deployment.

    ``access_token`` is a ``SecretStr``: its repr is masked, it is never
    serialized into a manifest or a log line, and only the client reads it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_url: str = Field(min_length=1, max_length=500)
    access_token: SecretStr
    #: Finite timeout of one HTTP call, in seconds.
    timeout_seconds: float = Field(default=30.0, gt=0.0, le=600.0)
    #: Upper bound on the text of one answer, in characters.
    max_response_chars: int = Field(default=262_144, ge=1_024, le=4_194_304)
    #: Total attempts of one completion, including the first one.
    max_attempts: int = Field(default=3, ge=1, le=10)
    #: First retry backoff of a transient upstream failure, in seconds.
    retry_initial_seconds: float = Field(default=1.0, ge=0.0, le=60.0)
    #: Upper bound on one retry wait, in seconds.
    retry_max_seconds: float = Field(default=30.0, ge=0.0, le=300.0)

    @classmethod
    def from_config(cls, config: NlqConfig) -> LlmCenterChatSettings:
        """Read one deployment's llm-center coordinates; refuse an incomplete pair."""
        if not config.llm_center_base_url:
            raise ValueError("NLQ_LLM_CENTER_BASE_URL is required to call llm-center")
        token = config.llm_center_access_token
        if not token.get_secret_value():
            raise ValueError("NLQ_LLM_CENTER_ACCESS_TOKEN is required to call llm-center")
        return cls(
            base_url=AsyncLlmCenterClient.normalize_base_url(config.llm_center_base_url),
            access_token=token,
            timeout_seconds=config.llm_center_timeout_seconds,
            max_response_chars=config.llm_center_max_response_chars,
        )


class LlmCenterWire:
    """Translate between NLQ's Port types and llm-center's wire contracts."""

    #: llm-center's own default budget; used when the Port request sets none.
    DEFAULT_DEADLINE_MS = 30_000
    #: The contract's upper bound on ``deadline_ms``.
    MAX_DEADLINE_MS = 3_600_000

    @classmethod
    def deadline_ms(cls, request: ChatCompletionRequest) -> int:
        """The bounded request budget: the caller's deadline or the default."""
        deadline = request.deadline_ms
        if deadline is None:
            deadline = cls.DEFAULT_DEADLINE_MS
        return max(1, min(deadline, cls.MAX_DEADLINE_MS))

    @classmethod
    def to_request(cls, request: ChatCompletionRequest) -> LlmCenterChatRequest:
        """One Port request as the REST body."""
        deadline = cls.deadline_ms(request)
        return LlmCenterChatRequest(
            messages=tuple(
                Message(role=message.role, content=(TextPart(text=message.text),))
                for message in request.messages
            ),
            model=request.model,
            max_output_tokens=request.max_output_tokens,
            temperature=request.temperature,
            seed=request.seed,
            deadline_ms=min(deadline, cls.MAX_DEADLINE_MS),
        )

    @classmethod
    def from_response(cls, response: LlmCenterChatResponse) -> ChatCompletion:
        """One REST answer projected onto the Port result."""
        return ChatCompletion(
            text="".join(part.text for part in response.message.content),
            finish_reason=response.finish_reason,
            binding=ChatBinding(
                provider=response.binding.provider,
                model=response.binding.model,
                upstream_model=response.binding.upstream_model,
                revision=response.binding.revision,
            ),
            usage=ChatUsage(
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                reasoning_tokens=response.usage.reasoning_tokens,
            ),
            cost=ChatCost(
                amount=response.cost.amount,
                currency=response.cost.currency,
                price_version=response.cost.price_version,
            ),
        )


class LlmCenterErrorTranslator:
    """Map every llm-center client failure onto NLQ's error vocabulary."""

    @classmethod
    def translate(cls, exc: LlmCenterClientError) -> NlqError:
        """The NLQ refusal a caller sees for one upstream failure."""
        details: dict[str, object] = {"upstream": type(exc).__name__}
        if exc.request_id:
            details["request_id"] = exc.request_id
        if isinstance(exc, LlmCenterProtocolError):
            return QueryGenerationFailedError(
                "llm-center answered outside its wire contract",
                details={**details, "reason": "protocol"},
            )
        if isinstance(exc, LlmCenterTimeoutError):
            return ModelUnavailableError(
                "llm-center timed out",
                details={**details, "reason": "timeout", "retryable": True},
            )
        if isinstance(exc, LlmCenterTransportError):
            return ModelUnavailableError(
                "llm-center is unreachable",
                details={**details, "reason": "transport", "retryable": True},
            )
        if isinstance(exc, LlmCenterRateLimitedError):
            return ModelUnavailableError(
                "llm-center rate-limited the call",
                details={**details, "reason": "rate_limited", "status": exc.status},
                retry_after_seconds=exc.retry_after or 0.0,
            )
        if isinstance(exc, LlmCenterUnauthorizedError):
            return ModelUnavailableError(
                "llm-center refused the credential",
                details={**details, "reason": "unauthorized", "status": exc.status},
            )
        if isinstance(exc, LlmCenterForbiddenError):
            return ModelUnavailableError(
                "llm-center denied the call",
                details={**details, "reason": "forbidden", "status": exc.status},
            )
        if isinstance(exc, LlmCenterRequestError):
            return ModelRequestRejectedError(
                "llm-center rejected the request",
                details={
                    **details,
                    "reason": exc.code or "invalid_request",
                    "status": exc.status,
                },
            )
        if isinstance(exc, LlmCenterServerError):
            return ModelUnavailableError(
                "llm-center failed",
                details={
                    **details,
                    "reason": "server_error",
                    "status": exc.status,
                    "retryable": True,
                },
            )
        if isinstance(exc, LlmCenterHttpError):
            return ModelUnavailableError(
                f"llm-center answered HTTP {exc.status}",
                details={**details, "reason": "http_error", "status": exc.status},
            )
        return ModelUnavailableError(
            "llm-center call failed",
            details={**details, "reason": "client_error"},
        )


class AsyncLlmCenterChatAdapter(AsyncChatPort):
    """The async ChatPort over llm-center's REST client.

    One adapter owns one client (and its HTTP connection pool) for the life of
    the deployment; an injected client stays owned by the caller and is not
    closed by :meth:`aclose`. The response is bounded before it leaves the
    adapter: a model answer over ``max_response_chars`` is a generation
    failure, never a silently truncated plan.
    """

    #: Upstream failure reasons that are transient and worth another attempt.
    RETRYABLE_REASONS: frozenset[str] = frozenset(
        {"rate_limited", "server_error", "timeout", "transport"}
    )

    def __init__(
        self,
        settings: LlmCenterChatSettings,
        catalog: ChatCatalog | None = None,
        *,
        client: AsyncLlmCenterClient | None = None,
    ) -> None:
        self._settings = settings
        self._catalog = catalog if catalog is not None else ChatCatalog()
        self._owns_client = client is None
        self._client = (
            client
            if client is not None
            else AsyncLlmCenterClient(
                settings.base_url,
                settings.access_token,
                timeout=httpx.Timeout(settings.timeout_seconds),
            )
        )

    @property
    def settings(self) -> LlmCenterChatSettings:
        return self._settings

    @property
    def catalog(self) -> ChatCatalog:
        return self._catalog

    async def aclose(self) -> None:
        """Close the HTTP client only when this adapter created it."""
        if self._owns_client:
            await self._client.aclose()

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletion:
        """One non-streaming completion, translated, retried and bounded.

        Transient upstream failures (rate limit, server error, timeout,
        transport) are retried up to ``max_attempts`` within the request's own
        deadline budget, honoring an upstream ``retry_after`` hint and an
        exponential backoff, so one 429 does not turn a valid question into a
        provider error. A permanent failure or an exhausted budget is raised
        as the same typed refusal the first attempt produced.
        """
        wire = LlmCenterWire.to_request(request)
        deadline_seconds = LlmCenterWire.deadline_ms(request) / 1_000.0
        started = time.monotonic()
        attempt = 0
        while True:
            attempt += 1
            try:
                response = await self._client.chat(wire)
                break
            except LlmCenterClientError as exc:
                failure = LlmCenterErrorTranslator.translate(exc)
                if not self.retryable(failure, attempt, started, deadline_seconds):
                    raise failure from exc
                await asyncio.sleep(self.retry_delay(failure, attempt))
            except ValidationError as exc:
                raise ModelRequestRejectedError(
                    "the completion request does not fit llm-center's contract",
                    details={"reason": "invalid_request", "error": type(exc).__name__},
                ) from exc
        completion = LlmCenterWire.from_response(response)
        limit = self._settings.max_response_chars
        if len(completion.text) > limit:
            raise QueryGenerationFailedError(
                "the model answer exceeds the configured bound",
                details={"reason": "response_too_large", "max_chars": limit},
            )
        return completion

    def retryable(
        self,
        failure: NlqError,
        attempt: int,
        started: float,
        deadline_seconds: float,
    ) -> bool:
        """Whether another attempt fits the attempt count and deadline budget."""
        if attempt >= self._settings.max_attempts:
            return False
        if not isinstance(failure, ModelUnavailableError):
            return False
        if failure.details.get("reason") not in self.RETRYABLE_REASONS:
            return False
        delay = self.retry_delay(failure, attempt)
        return (time.monotonic() - started) + delay < deadline_seconds

    def retry_delay(self, failure: NlqError, attempt: int) -> float:
        """The wait before retrying: the upstream hint or backoff, bounded."""
        hint = 0.0
        if isinstance(failure, ModelUnavailableError):
            hint = failure.retry_after_seconds or failure.retry_after or 0.0
        exponential = self._settings.retry_initial_seconds * (2 ** (attempt - 1))
        bounded = min(max(hint, exponential), self._settings.retry_max_seconds)
        return max(0.0, bounded)


class LlmCenterChatAdapter(ChatPort):
    """The synchronous ChatPort over the same REST client.

    Asymmetry, documented on purpose: llm-center's caller client is
    async-only, so each synchronous call runs one short event loop
    (``asyncio.run``) with its own HTTP client. Inside a running loop it
    refuses with :class:`ModelUnavailableError` instead of deadlocking -- there
    :class:`AsyncLlmCenterChatAdapter` is the right object.
    """

    def __init__(
        self,
        settings: LlmCenterChatSettings,
        catalog: ChatCatalog | None = None,
    ) -> None:
        self._settings = settings
        self._catalog = catalog if catalog is not None else ChatCatalog()

    @property
    def settings(self) -> LlmCenterChatSettings:
        return self._settings

    @property
    def catalog(self) -> ChatCatalog:
        return self._catalog

    def complete(self, request: ChatCompletionRequest) -> ChatCompletion:
        """One completion, run on a private event loop."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self._complete(request))
        raise ModelUnavailableError(
            "the synchronous llm-center adapter cannot run inside an event loop",
            details={"reason": "event_loop_running"},
        )

    async def _complete(self, request: ChatCompletionRequest) -> ChatCompletion:
        adapter = AsyncLlmCenterChatAdapter(self._settings, self._catalog)
        try:
            return await adapter.complete(request)
        finally:
            await adapter.aclose()


class LlmCenterChatProvider:
    """Build the llm-center adapter of one deployment from typed config."""

    @classmethod
    def settings(cls, config: NlqConfig) -> LlmCenterChatSettings:
        return LlmCenterChatSettings.from_config(config)

    @classmethod
    def async_port(
        cls,
        config: NlqConfig,
        catalog: ChatCatalog | None = None,
        *,
        client: AsyncLlmCenterClient | None = None,
    ) -> AsyncLlmCenterChatAdapter:
        return AsyncLlmCenterChatAdapter(cls.settings(config), catalog, client=client)

    @classmethod
    def sync_port(
        cls,
        config: NlqConfig,
        catalog: ChatCatalog | None = None,
    ) -> LlmCenterChatAdapter:
        return LlmCenterChatAdapter(cls.settings(config), catalog)


__all__ = [
    "AsyncLlmCenterChatAdapter",
    "LlmCenterChatAdapter",
    "LlmCenterChatProvider",
    "LlmCenterChatSettings",
    "LlmCenterErrorTranslator",
    "LlmCenterWire",
]
