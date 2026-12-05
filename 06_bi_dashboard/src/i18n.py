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
    "Naradhiwas Ratchanakharin Road": ("Naradhiwas Rd", "ถ.นราธิวาสราชนครินทร์"),
    "Old Town - Dusit - Rama 5": ("Old Town & Dusit", "เมืองเก่า–ดุสิต"),
    "Phahon Yothin": ("Phahon Yothin Rd", "ถ.พหลโยธิน"),
    "Phetchaburi Road": ("Phetchaburi Rd", "ถ.เพชรบุรี"),
    "Rama 5 Road": ("Rama 5 Rd", "ถ.พระราม 5"),
    "Ratchadaphisek": ("Ratchadaphisek Rd", "ถ.รัชดาภิเษก"),
    "Samsen Road": ("Samsen Rd", "ถ.สามเสน"),
    "Thon Buri - Charoen Nakhon - Borommaratchachonnani": ("Thonburi side (Charoen Nakhon–Borommaratchachonnani)", "ฝั่งธนฯ (เจริญนคร–บรมราชชนนี)"),
}

ROAD_TYPE_NAMES: dict[str, tuple[str, str]] = {
    "Central Motorcycle Intersections": ("Motorbike Intersections", "ทางแยกมอเตอร์ไซค์"),
    "All-Day Heavy Traffic": ("All-Day Jam", "ติดทั้งวัน"),
    "Weekday Evening Outbound": ("Evening Outbound", "ติดขาออกช่วงเย็น"),
    "Outer Freight & Weekend Roads": ("Trucks & Weekends", "รถใหญ่ & วันหยุด"),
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


# ── Short junction / camera names for pickers and titles ──────────────────────────────────────────────
import re as _re  # noqa: E402

_EN_PREFIX = _re.compile(r"^(Footbridge )?(in front of |near |opposite |entrance to |directional sign gantry to |under |at )", _re.I)
_EN_WORDS = (
    (r"\bIntersection\b", "Jct"), (r"\bRoundabout\b", "Circle"), (r"\bRoad\b", "Rd"),
    (r"Ratchadaphisek", "Ratchada"), (r"Naradhiwas Ratchanakharin", "Naradhiwas"), (r"Sutthisan Winitchai", "Sutthisan"),
    (r"\bThe\b ", ""), (r"\bHospital\b", "Hosp."), (r"\bSchool\b", "School"),
)
_TH_PREFIX = _re.compile(r"^(สะพานลอย)?(ใกล้|หน้า|ตรงข้าม|บริเวณใต้|แนว|โครงสร้างป้ายบอกทางขึ้น)?")
_TH_WORDS = (
    (r"ทางแยก", "แยก"), (r"ปากซอย", "ซ."), (r"ซอย ?", "ซ."), (r"ถนน", "ถ."), (r"โรงพยาบาล", "รพ."), (r"โรงเรียน", "รร."),
    (r"พระรามที่ ", "พระราม "), (r"บริษัท ", ""), (r" จำกัด", ""), (r"รัชดาภิเษก", "รัชดาฯ"), (r"นราธิวาสราชนครินทร์", "นราธิวาสฯ"),
    (r"สุทธิสารวินิจฉัย", "สุทธิสาร"), (r"พระตำหนักจิตรลดารโหฐาน", "พระตำหนักจิตรลดาฯ"),
)
# Names the rules can't shorten well
_PLACE_OVERRIDES: dict[int, tuple[str, str]] = {
    11: ("Ratchawithi Soi 6", "ซ.ราชวิถี 6"),
    68: ("Bangkok Bank, Worachak", "ธ.กรุงเทพ วรจักร"),
    70: ("Bank of Thailand, Samsen", "ธปท. ถ.สามเสน"),
    1361: ("Bank of Thailand, Samsen", "ธปท. ถ.สามเสน"),
    141: ("PTT HQ, Vibhavadi", "ปตท. ถ.วิภาวดีฯ"),
    169: ("Wat Sao Hin, Wong Sawang", "วัดเสาหิน ถ.วงศ์สว่าง"),
    186: ("Rama 3 Bridge ramp, Ratchada", "ทางขึ้นสะพานพระราม 3"),
    188: ("Rama 3 Soi 68", "พระราม 3 ซ.68"),
    233: ("Chitralada Palace, Rama 5", "ตรงข้ามจิตรลดาฯ ถ.พระราม 5"),
    1063: ("Chitralada Palace, Rama 5", "ตรงข้ามจิตรลดาฯ ถ.พระราม 5"),
    251: ("Wat Makkasan, Phetchaburi", "วัดมักกะสัน ถ.เพชรบุรี"),
    411: ("Phra Athit Rd", "ถ.พระอาทิตย์"),
    412: ("Phra Athit Rd", "ถ.พระอาทิตย์"),
    413: ("Tanao Rd", "ถ.ตะนาว"),
    414: ("Memorial Bridge", "ใต้สะพานพุทธ"),
    529: ("Phutthamonthon Sai 2", "พุทธมณฑล สาย 2"),
    572: ("Taling Chan ramp", "ทางขึ้นตลิ่งชัน"),
    1039: ("Narit Damrat Bridge", "สะพานนริศดำรัส"),
    1188: ("Chimphli Interchange", "ต่างระดับฉิมพลี"),
    1408: ("Thiam Ruam Mit Jct", "แยกเทียมร่วมมิตร"),
    277: ("Victory Monument", "อนุสาวรีย์ชัยฯ"),
    915: ("Wongwian Yai", "วงเวียนใหญ่"),
}


def _short_en(name: str) -> str:
    s = _re.sub(r"\s*\([^)]*\)", "", str(name)).strip()
    s = _EN_PREFIX.sub("", s)
    road = ""
    m = _re.search(r"\s+on\s+(.+)$", s)
    if m:
        road, s = m.group(1), s[: m.start()]
    for pat, rep in _EN_WORDS:
        s, road = _re.sub(pat, rep, s), _re.sub(pat, rep, road)
    s = _re.sub(r"^Soi (\D+?) (\d[\d/]*)$", r"\1 Soi \2", s)
    if road and road.split()[0] not in s:
        s = f"{s}, {road.replace(' Rd', '')}"
    s = s.replace(" - ", "–").replace("-", "–")
    return s[:1].upper() + s[1:]


def _short_th(name: str) -> str:
    s = _re.sub(r"\s*\([^)]*\)", "", str(name)).strip()
    s = _TH_PREFIX.sub("", s)
    for pat, rep in _TH_WORDS:
        s = _re.sub(pat, rep, s)
    m = _re.search(r"\s+ถ\.(\S+.*)$", s)
    if m and m.group(1).split()[0][:6] in s[: m.start()]:
        s = s[: m.start()]
    return s.strip()


def _side(name: str) -> str:
    """Which side / road a camera faces, from the '(...)' part of its full name."""
    m = _re.search(r"\(([^)]*)\)", str(name))
    if not m or m.group(1).startswith("Camera"):
        return ""
    s = _re.sub(r"^(ด้าน|หน้าอาคาร|หน้า)", "", m.group(1)).replace(" Road side", "").replace(" Road", "").replace(" Tower", "")
    for pat, rep in _EN_WORDS + _TH_WORDS:
        s = _re.sub(pat, rep, s)
    return s.strip()


def place_labels(meta_df: Any) -> dict[int, str]:
    """Short, unique, localized label per camera for pickers (e.g. 'Ratchada–Lat Phrao Jct · Inbound')."""
    th = get_lang() == "th"
    rows = []
    for r in meta_df.itertuples():
        cid = int(r.cam_id)
        en, thn = _PLACE_OVERRIDES.get(cid, (_short_en(r.location_en), _short_th(r.location_th or r.location_en)))
        rows.append((cid, thn if th else en, str(r.location_th if th else r.location_en), getattr(r, "direction", None)))
    base_count: dict[str, int] = {}
    for _, b, _, _ in rows:
        base_count[b] = base_count.get(b, 0) + 1
    first: dict[int, str] = {}
    for cid, b, full, direction in rows:
        lbl = b
        if base_count[b] > 1:
            side = _side(full)
            if isinstance(direction, str) and direction in ("Inbound", "Outbound"):
                lbl = f"{b} · {tr(direction, 'ขาเข้า' if direction == 'Inbound' else 'ขาออก')}"
            elif side:
                lbl = f"{b} · {side}"
        first[cid] = lbl
    # Anything still identical gets numbered: (cam 1), (cam 2), …
    totals: dict[str, int] = {}
    for lbl in first.values():
        totals[lbl] = totals.get(lbl, 0) + 1
    seen: dict[str, int] = {}
    out: dict[int, str] = {}
    for cid, lbl in first.items():
        if totals[lbl] > 1:
            seen[lbl] = seen.get(lbl, 0) + 1
            lbl = f"{lbl} ({tr('cam', 'กล้อง')} {seen[lbl]})"
        out[cid] = lbl
    return out


def place_title(row: Any) -> str:
    """Short localized name for one camera row (no de-duplication)."""
    cid = int(row["cam_id"])
    if cid in _PLACE_OVERRIDES:
        return tr(*_PLACE_OVERRIDES[cid])
    return tr(_short_en(row["location_en"]), _short_th(row.get("location_th") or row["location_en"]))


DISTRICT_TH: dict[str, str] = {
    "Bang Kapi": "บางกะปิ", "Bang Rak": "บางรัก", "Bang Sue": "บางซื่อ", "Chatuchak": "จตุจักร", "Din Daeng": "ดินแดง",
    "Dusit": "ดุสิต", "Huai Khwang": "ห้วยขวาง", "Khlong San": "คลองสาน", "Pathum Wan": "ปทุมวัน", "Phaya Thai": "พญาไท",
    "Phra Nakhon": "พระนคร", "Pom Prap Sattru Phai": "ป้อมปราบศัตรูพ่าย", "Ratchathewi": "ราชเทวี", "Sathon": "สาทร",
    "Suan Luang": "สวนหลวง", "Taling Chan": "ตลิ่งชัน", "Thawi Watthana": "ทวีวัฒนา", "Thon Buri": "ธนบุรี", "Yan Nawa": "ยานนาวา",
}


def district_name(raw: Any) -> str:
    """'Dusit district' / 'เขตดุสิต'."""
    s = str(raw)
    return tr(f"{s} district", f"เขต{DISTRICT_TH.get(s, s)}")
