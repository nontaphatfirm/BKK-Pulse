"""BKK-Pulse: Bangkok traffic intelligence dashboard (Task 06 Streamlit app)."""

from __future__ import annotations

from pathlib import Path
import sys

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_loader import (  # noqa: E402
    load_analytics_metrics,
    load_camera_meta,
    load_cleaning_summary,
    load_external_context,
    load_future_planner_model,
    load_lgbm_forecaster,
    load_quality_manifest,
    load_task04_tables,
    load_task05_artifacts,
    load_vehicle_counts,
)
from i18n import tr  # noqa: E402
from tabs.tab1_live_pulse_map import render_live_map, render_trip_planner  # noqa: E402
from tabs.tab2_corridor_and_tidal import (  # noqa: E402
    render_corridor_waves,
    render_road_types,
    render_tidal_flow,
)
from tabs.tab3_weather_and_ml import (  # noqa: E402
    render_model_accuracy,
    render_rain_air_risk,
    render_rain_whatif,
)
from tabs.tab4_network_health import render_camera_health  # noqa: E402

# Fonts (Figtree body, EB Garamond headings) live in .streamlit/config.toml at the repo root.
_CSS = """
<style>
.block-container {padding-top: 1.5rem; max-width: 1360px;}
header[data-testid="stHeader"] {background: transparent;}
.st-key-brand h1 {font-size: 2.1rem; margin: 0; padding: 0;}
.st-key-brand p {margin: 0;}
/* Main sections: slim glass capsule (content width) with icons */
.st-key-maintabs {
  background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.08);
  border-radius: 999px; padding: 5px !important; margin: .9rem 0 .4rem; gap: 2px !important;
  width: fit-content !important; backdrop-filter: blur(20px);
}
.st-key-maintabs [data-testid="stPageLink"] a {
  border: none; border-radius: 999px; padding: .45rem 1.25rem; white-space: nowrap;
  transition: background .2s ease, color .2s ease;
}
.st-key-maintabs [data-testid="stPageLink"] a p {font-size: 1rem; font-weight: 500; color: rgba(245,245,247,.62);}
.st-key-maintabs [data-testid="stPageLink"] a [data-testid="stIconMaterial"] {color: rgba(245,245,247,.5);}
.st-key-maintabs [data-testid="stPageLink"] a:hover {background: rgba(255,255,255,.06);}
[class*="st-key-tabon-"] [data-testid="stPageLink"] a,
[class*="st-key-tabon-"] [data-testid="stPageLink"] a:hover {background: rgba(255,255,255,.14);}
[class*="st-key-tabon-"] [data-testid="stPageLink"] a p {color: #F5F5F7; font-weight: 600;}
[class*="st-key-tabon-"] [data-testid="stPageLink"] a [data-testid="stIconMaterial"] {color: #0A84FF;}
/* Sub-pages: small pills under the page title */
.st-key-subnav {margin: .25rem 0 1rem; gap: .4rem !important;}
.st-key-subnav [data-testid="stPageLink"] a {
  background: rgba(255,255,255,.06); border: none; border-radius: 999px; padding: .1rem .85rem; white-space: nowrap;
}
.st-key-subnav [data-testid="stPageLink"] a p {font-size: .9rem; color: rgba(245,245,247,.75);}
.st-key-subnav [data-testid="stPageLink"] a:hover {background: rgba(255,255,255,.11);}
[class*="st-key-subon-"] [data-testid="stPageLink"] a,
[class*="st-key-subon-"] [data-testid="stPageLink"] a:hover {background: #0A84FF;}
[class*="st-key-subon-"] [data-testid="stPageLink"] a p {color: #fff; font-weight: 600;}
/* Cards */
[data-testid="stMetric"] {background: #242426;}
/* Type scale & hierarchy */
.bkk-lede {font-size: 1.12rem; opacity: .68; margin: -.4rem 0 .6rem; line-height: 1.5;}
[data-testid="stMetricLabel"] p {font-size: .98rem !important; font-weight: 500; opacity: .75;}
[data-testid="stMetricValue"] {font-weight: 650; font-size: 2.5rem !important; line-height: 1.15;}
[data-testid="stMetricDelta"] {font-size: .9rem;}
[data-testid="stMetric"] {padding: 1.1rem 1.25rem !important;}
[data-testid="stCaptionContainer"] p {font-size: .92rem;}
[data-testid="stExpander"] summary p {font-size: 1.02rem; font-weight: 600;}
[data-testid="stWidgetLabel"] p {font-size: .95rem; font-weight: 500;}
h3 {margin-top: .6rem;}
/* Rounded media: maps, charts, CCTV frames */
[data-testid="stPlotlyChart"], [data-testid="stImage"] img {border-radius: 16px; overflow: hidden;}
/* Apple-style continuous ("squircle") corners where the browser supports them */
@supports (corner-shape: squircle) {
  [data-testid="stVerticalBlock"], [data-testid="stMetric"], [data-testid="stAlertContainer"],
  [data-testid="stExpander"] details, [data-testid="stDataFrameResizable"],
  [data-testid="stPlotlyChart"], [data-testid="stImage"] img,
  [data-testid="stMarkdownContainer"] div[style*="border-radius"] {
    corner-shape: squircle; border-radius: 24px !important;
  }
  [data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"] {
    corner-shape: squircle; border-radius: 18px !important;
  }
  [data-testid="stMarkdownContainer"] div[style*="border-radius"] div[style*="border-radius"] {border-radius: 16px !important;}
}
h2 {padding-top: .5rem;}
</style>
"""


def _brand_header(is_sample: bool) -> None:
    scope = tr("5-camera sample", "ตัวอย่าง 5 กล้อง") if is_sample else tr("100 CCTV cameras", "กล้อง CCTV 100 จุด")
    left, right = st.columns([6, 1], vertical_alignment="center")
    with left, st.container(key="brand"):
        st.title("BKK-Pulse", anchor=False)
        st.caption(tr(f"Bangkok traffic intelligence · {scope}", f"ระบบวิเคราะห์จราจรกรุงเทพฯ · {scope}"))
    with right:
        st.segmented_control(
            "Language",
            ["en", "th"],
            default="en",
            required=True,
            format_func=lambda code: "EN" if code == "en" else "ไทย",
            key="app_lang",
            label_visibility="collapsed",
            width="stretch",
        )


def _main_tabs(groups: dict[str, list[st.Page]], current: st.Page) -> list[st.Page]:
    """Four large tabs. Each opens the sub-page last viewed in that group. Returns the active group's pages."""
    last: dict[int, str] = st.session_state.setdefault("_last_subpage", {})
    icons = (":material/traffic:", ":material/route:", ":material/thunderstorm:", ":material/videocam:")
    active: list[st.Page] = []
    with st.container(key="maintabs", horizontal=True, width="content"):
        for gi, (group, pages) in enumerate(groups.items()):
            is_on = any(pg.url_path == current.url_path for pg in pages)
            if is_on:
                last[gi] = current.url_path
                active = pages
            target = next((pg for pg in pages if pg.url_path == last.get(gi)), pages[0])
            with st.container(key=f"{'tabon' if is_on else 'taboff'}-{gi}", width="content"):
                st.page_link(target, label=group, icon=icons[gi])
    return active


def _sub_nav(pages: list[st.Page], current: st.Page) -> None:
    """Small sub-page switcher, rendered by `page_header` under the page title."""
    if len(pages) < 2:
        return
    with st.container(key="subnav", horizontal=True):
        for pg in pages:
            state = "subon" if pg.url_path == current.url_path else "suboff"
            with st.container(key=f"{state}-{pg.url_path or 'home'}", width="content"):
                st.page_link(pg)


# Larger default chart text for readability.
pio.templates["bkk"] = go.layout.Template(layout=dict(font=dict(size=14), legend=dict(font=dict(size=14))))
pio.templates.default = "plotly+bkk"


def main() -> None:
    st.set_page_config(
        page_title="BKK-Pulse",
        page_icon="🚦",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(_CSS, unsafe_allow_html=True)

    meta_df = load_camera_meta()
    manifest_df = load_quality_manifest()
    cleaning_summary = load_cleaning_summary()
    vc_df, is_sample = load_vehicle_counts()
    analytics_df = load_analytics_metrics()
    ext_df = load_external_context()
    t4 = load_task04_tables()
    t5 = load_task05_artifacts()
    booster_bundle = load_lgbm_forecaster()
    future_bundle = load_future_planner_model()

    base = (meta_df, manifest_df, vc_df, analytics_df, ext_df, t4, t5)
    ml = (*base, booster_bundle)

    # Language must be known before page titles are translated.
    _brand_header(is_sample)

    def page(fn, title: str, slug: str, default: bool = False) -> st.Page:  # noqa: ANN001
        return st.Page(fn, title=title, url_path=slug, default=default)

    groups = {
        tr("Traffic", "การจราจร"): [
            page(lambda: render_live_map(*base), tr("Live map", "แผนที่สด"), "live", default=True),
            page(lambda: render_trip_planner(*base, future_bundle=future_bundle), tr("Trip planner", "วางแผนเดินทาง"), "trip"),
        ],
        tr("Corridors", "ถนนสายหลัก"): [
            page(lambda: render_corridor_waves(t4), tr("Corridor waves", "คลื่นรถติด"), "corridors"),
            page(lambda: render_tidal_flow(t4), tr("Tidal flow", "เลนสวน"), "tidal"),
            page(lambda: render_road_types(t4), tr("Road types", "ประเภทถนน"), "road-types"),
        ],
        tr("Rain & AI", "ฝนและ AI"): [
            page(lambda: render_rain_whatif(*ml), tr("Rain what-if", "จำลองฝน"), "what-if"),
            page(lambda: render_rain_air_risk(*ml), tr("Rain & air risk", "เสี่ยงฝนและฝุ่น"), "risk"),
            page(lambda: render_model_accuracy(*ml, future_bundle=future_bundle), tr("Model accuracy", "ความแม่นยำโมเดล"), "accuracy"),
        ],
        tr("Network", "เครือข่าย"): [
            page(lambda: render_camera_health(meta_df, manifest_df, cleaning_summary), tr("Camera health", "สุขภาพกล้อง"), "cameras"),
        ],
    }
    current = st.navigation(groups, position="hidden")
    group_pages = _main_tabs(groups, current)
    st.session_state["_subnav"] = lambda: _sub_nav(group_pages, current)
    current.run()


if __name__ == "__main__":
    main()
