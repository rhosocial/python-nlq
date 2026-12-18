# src/rhosocial/nlq/web/i18n.py

"""Language negotiation and gettext catalog loading for the Web pages.

Negotiation is the framework's :class:`LocalePolicy`, so the Web surface obeys
the same rules as every other agentplane application: the explicit cookie
wins, then ``Accept-Language`` by quality, then English. Six United Nations
working languages are shipped; Chinese is delivered only as modern Simplified
Chinese (``zh-TW`` and ``zh-Hant`` readers get the ``zh_CN`` catalog), close
languages map explicitly (``pt``/``gl``/``ca`` to Spanish, ``uk``/``be`` to
Russian, ``fa``/``ur`` to Arabic) and everything else falls back to English.

Catalogs are Babel ``.po`` files: read at first use, compiled to an in-memory
``.mo`` image and cached per language. No ``.mo`` file is checked in.
"""

from __future__ import annotations

import gettext
from io import BytesIO
from pathlib import Path

from babel.messages.mofile import write_mo
from babel.messages.pofile import read_po
from rhosocial.agentplane.core.locale import LocalePolicy


class WebI18n:
    """The shipped languages, the negotiation policy and their catalogs."""

    LANGUAGE_COOKIE = "NLQ_WEB_LANG"
    LOCALES_DIRECTORY = Path(__file__).resolve().parent / "locales"

    def __init__(
        self,
        locales_dir: Path | None = None,
        *,
        policy: LocalePolicy | None = None,
    ) -> None:
        self._locales_dir = Path(locales_dir or self.LOCALES_DIRECTORY)
        self._policy = policy or LocalePolicy(
            available=frozenset({"en", "zh-CN", "ar", "fr", "ru", "es"})
        )
        self._catalogs: dict[str, gettext.NullTranslations] = {}

    @classmethod
    def discover(cls, locales_dir: Path | None = None) -> WebI18n:
        """A policy over the catalogs actually present in *locales_dir*."""
        directory = Path(locales_dir or cls.LOCALES_DIRECTORY)
        return cls(
            directory,
            policy=LocalePolicy.discover([directory], cookie=cls.LANGUAGE_COOKIE),
        )

    @property
    def policy(self) -> LocalePolicy:
        return self._policy

    @property
    def locales_dir(self) -> Path:
        return self._locales_dir

    def match(self, tag: str | None) -> str | None:
        """The shipped language *tag* asks for, or ``None``."""
        return self._policy.match(tag)

    def resolve(self, *, cookie: str | None, accept_language: str | None) -> str:
        """The language to answer in: cookie, then header, then English."""
        return self._policy.resolve(cookie=cookie, accept_language=accept_language)

    def catalog(self, tag: str | None) -> str:
        """The gettext catalog code (``zh-CN`` -> ``zh_CN``)."""
        return self._policy.catalog(tag)

    def direction(self, tag: str | None) -> str:
        """``rtl`` for Arabic (and other right-to-left tags), ``ltr`` otherwise."""
        return self._policy.direction(tag)

    def html(self, tag: str | None) -> dict[str, str]:
        """The ``lang`` / ``dir`` attributes of the page root."""
        return self._policy.html(tag)

    def languages(self) -> tuple[tuple[str, str], ...]:
        """The switcher entries: the six UN languages first, each in its own name."""
        return self._policy.languages()

    def translations(self, tag: str | None) -> gettext.NullTranslations:
        """The catalog for *tag*; English and missing catalogs are passthrough."""
        code = self.catalog(tag)
        cached = self._catalogs.get(code)
        if cached is not None:
            return cached
        translations = self._load(code)
        self._catalogs[code] = translations
        return translations

    def _load(self, code: str) -> gettext.NullTranslations:
        path = self._locales_dir / code / "LC_MESSAGES" / "messages.po"
        if code == "en" or not path.is_file():
            return gettext.NullTranslations()
        with path.open("rb") as stream:
            catalog = read_po(stream)
        buffer = BytesIO()
        write_mo(buffer, catalog)
        buffer.seek(0)
        return gettext.GNUTranslations(buffer)
