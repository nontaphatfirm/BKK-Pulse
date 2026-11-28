"""Lightweight bilingual (English default / Thai toggle) i18n helpers for BKK-Pulse."""

from __future__ import annotations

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
