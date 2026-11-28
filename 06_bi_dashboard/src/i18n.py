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


# ── Names that come from the data (English only) → readable EN / TH labels ───────────────────────────
ROAD_NAMES: dict[str, tuple[str, str]] = {
    "Chakkraphatdiphong Road": ("Chakkraphatdiphong Rd", "ถ.จักรพรรดิพงษ์"),
    "East Bangkok (Ramkhamhaeng - On Nut)": ("East Bangkok (Ramkhamhaeng–On Nut)", "กรุงเทพฯ ตะวันออก (รามคำแหง–อ่อนนุช)"),
    "Naradhiwas Ratchanakharin Road": ("Naradhiwas Rd area (Sathorn–Silom)", "ย่าน ถ.นราธิวาสฯ (สาทร–สีลม)"),
    "Old Town - Dusit - Rama 5": ("Old Town & Dusit", "เมืองเก่า–ดุสิต"),
    "Phahon Yothin": ("Phahon Yothin Rd", "ถ.พหลโยธิน"),
    "Phetchaburi Road": ("Phetchaburi Rd", "ถ.เพชรบุรี"),
    "Rama 5 Road": ("Rama 5 Rd", "ถ.พระราม 5"),
    "Ratchadaphisek": ("Ratchadaphisek Rd", "ถ.รัชดาภิเษก"),
    "Samsen Road": ("Samsen Rd", "ถ.สามเสน"),
    "Thon Buri - Charoen Nakhon - Borommaratchachonnani": ("Thonburi side (Charoen Nakhon–Borommaratchachonnani)", "ฝั่งธนฯ (เจริญนคร–บรมราชชนนี)"),
}

ROAD_TYPE_NAMES: dict[str, tuple[str, str]] = {
    "Central Motorcycle Intersections": ("Inner-city motorbike junctions", "แยกใจกลางเมือง มอเตอร์ไซค์เยอะ"),
    "All-Day Heavy Traffic": ("Busy all day", "ติดเกือบทั้งวัน"),
    "Weekday Evening Outbound": ("Evening rush out of town", "ติดขาออกเมืองช่วงเย็น"),
    "Outer Freight & Weekend Roads": ("Outer roads: trucks & weekends", "ถนนรอบนอก รถบรรทุกเยอะ วันหยุดก็แน่น"),
}

PAIR_NAMES: dict[str, tuple[str, str]] = {
    "FB_01_LatPhrao_BigC": ("Lat Phrao (Big C)", "ลาดพร้าว (บิ๊กซี)"),
    "FB_02_Phyathai2": ("Phyathai 2 Hospital", "รพ.พญาไท 2"),
    "FB_03_Ratchada30": ("Ratchada Soi 30", "รัชดาฯ ซอย 30"),
    "FB_04_CriminalCourt": ("Criminal Court", "ศาลอาญา"),
    "FB_05_ChatuchakPark": ("Chatuchak Park", "สวนจตุจักร"),
    "FB_06_WatSuwan": ("Wat Suwan", "วัดสุวรรณ"),
}


def _named(table: dict[str, tuple[str, str]], raw: Any) -> str:
    pair = table.get(str(raw))
    return tr(*pair) if pair else str(raw)


def road_name(raw: Any) -> str:
    """Readable road / zone name for a corridor key from the data."""
    return _named(ROAD_NAMES, raw)


def road_type_name(raw: Any) -> str:
    """Readable name for a road-type (cluster) label from the data."""
    return _named(ROAD_TYPE_NAMES, raw)


def pair_name(raw: Any) -> str:
    """Readable place name for a footbridge camera-pair id."""
    return _named(PAIR_NAMES, raw)
