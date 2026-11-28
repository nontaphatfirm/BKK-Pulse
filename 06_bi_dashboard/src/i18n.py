"""Lightweight bilingual (English default / Thai toggle) i18n helpers for BKK-Pulse."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import streamlit as st

STATUS_EN_MAP: dict[str, str] = {
    "valid": "Valid",
    "frozen": "Frozen Frame",
    "white_error": "White Screen (Timeout)",
    "no_signal_error": "No Signal (Rainbow)",
    "corrupt_color": "Corrupt Color (YUV)",
    "manual_excluded": "Blurry / Manual QA",
    "missing": "Missing Signal",
}

STATUS_TH_MAP: dict[str, str] = {
    "valid": "ปกติ",
    "frozen": "ภาพค้าง",
    "white_error": "จอขาว (Timeout)",
    "no_signal_error": "ไม่มีสัญญาณ (Rainbow)",
    "corrupt_color": "ภาพสีเพี้ยน (YUV)",
    "manual_excluded": "ภาพมัว/คัดออก QA",
    "missing": "ขาดสัญญาณในช่วงเวลานี้",
}


def get_lang() -> str:
    """Return active dashboard language code (`'en'` default or `'th'`)."""
    return "th" if st.session_state.get("app_lang") == "th" else "en"


def tr(en: str, th: str) -> str:
    """Select English (default) or Thai string based on `st.session_state['app_lang']`."""
    return th if get_lang() == "th" else en


def status_label(status: str) -> str:
    """Return localized CCTV frame health status label."""
    s = str(status)
    mapping = STATUS_TH_MAP if get_lang() == "th" else STATUS_EN_MAP
    return mapping.get(s, s)


def _lang_key(key: str) -> str:
    nonce = st.session_state.get("_i18n_nonce", {}).get(key, 0)
    return f"{key}.{get_lang()}.{nonce}"


def force_choice(key: str, value: Any) -> None:
    """Programmatically select `value` for a `pick()` widget (e.g. from a map click).

    Bumps the widget's key so the browser renders a fresh widget showing the new value.
    Safe to call from widget callbacks.
    """
    st.session_state.setdefault("_i18n_choice", {})[key] = value
    nonces: dict[str, int] = st.session_state.setdefault("_i18n_nonce", {})
    nonces[key] = nonces.get(key, 0) + 1


def pick(widget: Callable[..., Any], label: str, options: Sequence[Any], *, key: str, index: int = 0, **kwargs: Any) -> Any:
    """Render a single-choice widget (selectbox / radio / segmented control) whose option labels are translated.

    Streamlit stores the *formatted* option label as widget state, so a translated
    `format_func` breaks the stored value when the language flips. We scope the widget
    key per language and carry the canonical selection across in session state.
    """
    opts = list(options)
    store: dict[str, Any] = st.session_state.setdefault("_i18n_choice", {})
    prev = store.get(key)
    if prev in opts:
        index = opts.index(prev)
    if getattr(widget, "__name__", "") in ("segmented_control", "pills"):
        kwargs.setdefault("required", True)
        value = widget(label, opts, default=opts[index] if opts else None, key=_lang_key(key), **kwargs)
    else:
        value = widget(label, opts, index=index, key=_lang_key(key), **kwargs)
    store[key] = value
    return value


def pick_many(widget: Callable[..., Any], label: str, options: Sequence[Any], *, key: str, default: Sequence[Any] = (), **kwargs: Any) -> list[Any]:
    """Multiselect counterpart of `pick`."""
    opts = list(options)
    store: dict[str, Any] = st.session_state.setdefault("_i18n_choice", {})
    prev = store.get(key)
    if isinstance(prev, list):
        default = [v for v in prev if v in opts]
    value = widget(label, opts, default=list(default), key=_lang_key(key), **kwargs)
    store[key] = list(value)
    return value
