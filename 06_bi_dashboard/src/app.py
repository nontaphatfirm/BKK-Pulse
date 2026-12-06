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

# Fonts live in .streamlit/config.toml at the repo root: Figtree body + K2D for Thai,
# EB Garamond headings + Noto Serif Thai for Thai. CSS below that sets font-family repeats those stacks.
_CSS = """
<style>
/* Google fonts named in .streamlit/config.toml: Figtree + K2D (body, Thai falls through to K2D),
   EB Garamond + Noto Serif Thai (headings). The heading fonts load only their 700 weight, so every heading renders
   bold whatever weight the CSS asks for (browsers fall back to the nearest available weight). */
@import url("https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600;700&family=K2D:wght@400;500;600;700&family=EB+Garamond:wght@700&family=Noto+Serif+Thai:wght@700&display=swap");
.block-container {padding-top: 1.5rem; max-width: 1360px;}
header[data-testid="stHeader"], header [data-testid="stToolbar"] {background: transparent; pointer-events: none;}
/* The invisible toolbar strip must not swallow clicks meant for the language switch; keep its own buttons clickable */
header[data-testid="stHeader"] button, header[data-testid="stHeader"] a, [data-testid="stMainMenu"] {pointer-events: auto;}
.st-key-brand h1 {font-size: 2.1rem; margin: 0; padding: 0;}
.st-key-brand p {margin: 0;}
/* Main sections: slim glass capsule (content width) with icons */
.st-key-maintabs {
  background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.08);
  border-radius: 999px; padding: 5px !important; margin: .9rem 0 .4rem; gap: 2px !important;
  width: fit-content !important; backdrop-filter: blur(20px);
}
.st-key-maintabs [data-testid="stPageLink"] a {
  border: none; border-radius: 999px; padding: .45rem .5rem; white-space: nowrap;
  width: 9.6rem; justify-content: center; position: relative; z-index: 1;
  transition: background .2s ease, color .2s ease;
}
.st-key-maintabs [data-testid="stPageLink"] a p {font-size: 1rem; font-weight: 500; color: rgba(245,245,247,.62);}
.st-key-maintabs [data-testid="stPageLink"] a [data-testid="stIconMaterial"] {color: rgba(245,245,247,.5);}
.st-key-maintabs [data-testid="stPageLink"] a:hover {background: rgba(255,255,255,.06);}
/* Active tab: a pill that slides in from the previously selected tab (--d = tabs travelled) */
[class*="st-key-tabon-"] {position: relative;}
[class*="st-key-tabon-"]::before {
  content: ""; position: absolute; inset: 0; border-radius: 999px; background: rgba(255,255,255,.14);
  box-shadow: 0 1px 8px rgba(0,0,0,.25); animation: bkkTabSlide .45s cubic-bezier(.22,.9,.24,1);
}
[class*="st-key-tabon-"] [data-testid="stPageLink"] a,
[class*="st-key-tabon-"] [data-testid="stPageLink"] a:hover {background: transparent !important;}
@keyframes bkkTabSlide {from {transform: translateX(calc(var(--d, 0) * (9.6rem + 2px)));} to {transform: translateX(0);}}
@keyframes bkkPop {from {transform: scale(.9); opacity: .4;} to {transform: scale(1); opacity: 1;}}
@keyframes bkkFadeUp {from {transform: translateY(6px); opacity: 0;} to {transform: none; opacity: 1;}}
[class*="st-key-tabon-"] [data-testid="stPageLink"] a p {color: #F5F5F7; font-weight: 600;}
[class*="st-key-tabon-"] [data-testid="stPageLink"] a [data-testid="stIconMaterial"] {color: #D4A574;}
/* Sub-pages: small pills under the page title */
.st-key-subnav {margin: .5rem 0 1.4rem; gap: .55rem !important;}
.st-key-subnav [data-testid="stPageLink"] a {
  background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.1); border-radius: 999px;
  padding: .5rem 1.35rem; white-space: nowrap; transition: background .2s ease, border-color .2s ease, transform .12s ease;
}
.st-key-subnav [data-testid="stPageLink"] a p {font-size: 1.08rem; font-weight: 500; color: rgba(245,245,247,.8);}
.st-key-subnav [data-testid="stPageLink"] a:hover {background: rgba(255,255,255,.12); border-color: rgba(212,165,116,.55);}
[class*="st-key-subon-"] [data-testid="stPageLink"] a {border-color: #D4A574; box-shadow: 0 4px 14px rgba(212,165,116,.25);}
[class*="st-key-subon-"] [data-testid="stPageLink"] a,
[class*="st-key-subon-"] [data-testid="stPageLink"] a:hover {background: #D4A574; animation: bkkPop .3s cubic-bezier(.22,.9,.24,1);}
[class*="st-key-subon-"] [data-testid="stPageLink"] a p {color: #1C1C1E; font-weight: 600;}
/* Smoothness: new content fades in instead of popping; no grey "stale" flash during reruns */
@keyframes bkkFadeIn {from {opacity: 0;} to {opacity: 1;}}
.stMainBlockContainer [data-testid="stElementContainer"], .stMainBlockContainer [data-testid="stLayoutWrapper"] {
  animation: bkkFadeIn .38s ease backwards;
}
[data-stale="true"] {opacity: 1 !important; transition: none !important;}
[data-testid="stImage"] img {animation: bkkFadeIn .35s ease backwards;}
html {scroll-behavior: smooth;}
/* Segmented controls everywhere (language switch, Original/Detected, filters): styled exactly like the four
   main tabs above: glass capsule track, a soft white pill that slides to the active option (see _SEGMENT_JS),
   white semibold label on the active option, muted labels elsewhere. */
[data-testid="stButtonGroup"] > div {
  position: relative; background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.08);
  border-radius: 999px; padding: 5px; gap: 2px; width: fit-content; max-width: 100%;
  backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px);
}
[data-testid="stButtonGroup"] button {
  position: relative; z-index: 1; border: none !important; background: transparent !important;
  border-radius: 999px !important; min-height: 2.1rem !important; padding: .25rem 1.1rem !important;
  cursor: pointer; transition: background .2s ease, color .2s ease;
}
[data-testid="stButtonGroup"] button:not([data-testid$="Active"]):hover {background: rgba(255,255,255,.06) !important;}
/* Extend each option's hit area over the track padding and the gap, so the whole pill is clickable */
[data-testid="stButtonGroup"] button {overflow: visible !important;}
[data-testid="stButtonGroup"] button::after {content: ""; position: absolute; inset: -5px -2px; border-radius: 999px;}
[data-testid="stButtonGroup"] button p {color: rgba(245,245,247,.62); font-weight: 500; transition: color .2s ease;}
[data-testid="stButtonGroup"] button [data-testid="stIconMaterial"] {color: rgba(245,245,247,.5);}
[data-testid="stButtonGroup"] button[data-testid$="Active"] p {color: #F5F5F7; font-weight: 600;}
[data-testid="stButtonGroup"] button[data-testid$="Active"] [data-testid="stIconMaterial"] {color: #D4A574;}
.bkk-seg-thumb {display: none !important;}
.bkk-seg-pill {
  position: absolute; left: 0; top: 0; z-index: 0; pointer-events: none; border-radius: 999px; opacity: 0;
  background: rgba(255,255,255,.14); box-shadow: 0 1px 8px rgba(0,0,0,.25);
  transition: transform .45s cubic-bezier(.22,.9,.24,1), width .45s cubic-bezier(.22,.9,.24,1),
              height .45s cubic-bezier(.22,.9,.24,1), opacity .2s ease;
}
.st-key-campick [data-testid="stButtonGroup"] > div {width: 100%; display: flex;}
.st-key-campick [data-testid="stButtonGroup"] button {flex: 1 1 0;}
/* Language switch: same capsule, buttons a little wider so EN / ไทย sit evenly */
.st-key-langsw {align-items: flex-end;}
.st-key-langsw [data-testid="stButtonGroup"] button {min-width: 3.6rem; padding: 0 1rem !important;}
/* Interactive affordance: every dropdown, popover button, toggle group and expander reacts on hover */
[data-baseweb="select"] > div {transition: background .18s ease, border-color .18s ease, box-shadow .18s ease; cursor: pointer;}
[data-baseweb="select"] > div:hover {
  background: #39393C !important; border-color: rgba(212,165,116,.65) !important; box-shadow: 0 0 0 3px rgba(212,165,116,.14);
}
[data-testid="stPopover"] button {transition: background .18s ease, border-color .18s ease, box-shadow .18s ease;}
[data-testid="stPopover"] button:hover {background: #39393C !important; border-color: rgba(212,165,116,.65) !important; box-shadow: 0 0 0 3px rgba(212,165,116,.14);}
[data-testid="stButtonGroup"] button:active {transform: scale(.96);}
[data-testid="stExpander"] summary {transition: background .18s ease;}
[data-testid="stExpander"] summary:hover {background: rgba(255,255,255,.05);}
[data-testid="stSlider"] [role="slider"] {transition: transform .15s ease, box-shadow .15s ease;}
[data-testid="stSlider"] [role="slider"]:hover {transform: scale(1.25); box-shadow: 0 0 0 6px rgba(212,165,116,.2);}
.st-key-maintabs [data-testid="stPageLink"] a:active, .st-key-subnav [data-testid="stPageLink"] a:active {transform: scale(.97);}
/* Cards: lifted surfaces so they don't melt into the background */
[data-testid="stMetric"] {background: #2C2C2E; border-color: rgba(255,255,255,.09) !important;}
[data-testid="stExpander"] details {background: #262628; border-color: rgba(255,255,255,.08) !important;}
[data-testid="stPopover"] button, [data-baseweb="select"] > div {background: #2C2C2E;}
/* KPI cards: full pastel fill, dark ink */
.bkk-kpi {
  background: var(--tone); border-radius: 22px; padding: 1.05rem 1.25rem 1.15rem; margin-bottom: 1rem;
  color: #1C1C1E; box-shadow: 0 6px 20px rgba(0,0,0,.18); animation: bkkFadeUp .4s ease backwards;
}
.bkk-kpi-top {display: flex; align-items: center; gap: .55rem; font-size: .98rem; font-weight: 500; color: rgba(28,28,30,.72);}
.bkk-kpi-ico {
  display: inline-flex; align-items: center; justify-content: center; width: 1.75rem; height: 1.75rem; border-radius: 9px;
  background: rgba(28,28,30,.12); color: #1C1C1E; font-size: .95rem;
}
.bkk-kpi-val {font-size: 2.4rem; font-weight: 700; line-height: 1.15; margin-top: .55rem; letter-spacing: -.01em; color: #1C1C1E;}
.bkk-kpi-sub {font-size: .92rem; font-weight: 500; color: rgba(28,28,30,.7); margin-top: .15rem;}
/* Camera picker block (filter + dropdown together) */
/* Live map toolbar (date / time / area / map options) stays pinned to the top while scrolling.
   Streamlit may wrap a keyed container in stLayoutWrapper; the wrapper then has to be the sticky box. */
[data-testid="stLayoutWrapper"]:has(> .st-key-t1-toolbar), .st-key-t1-toolbar,
[data-testid="stLayoutWrapper"]:has(> .st-key-t1-adv-toolbar), .st-key-t1-adv-toolbar,
[data-testid="stLayoutWrapper"]:has(> .st-key-wi-filters), .st-key-wi-filters {position: sticky; top: .4rem; z-index: 990;}
.st-key-t1-toolbar, .st-key-t1-adv-toolbar, .st-key-wi-filters {
  background: rgba(28,28,30,.94); backdrop-filter: blur(18px) saturate(1.4); -webkit-backdrop-filter: blur(18px) saturate(1.4);
  border: 1px solid rgba(255,255,255,.08); border-radius: 22px; padding: .55rem .9rem .7rem !important;
  box-shadow: 0 10px 28px rgba(0,0,0,.35);
}
.st-key-t1-toolbar [data-baseweb="select"] > div, .st-key-t1-adv-toolbar [data-baseweb="select"] > div, .st-key-t1-toolbar [data-testid="stPopover"] button {background: #2C2C2E;}
.st-key-t1-adv-toolbar {gap: .35rem !important; margin-bottom: .4rem;}
/* Trip planner: "AI forecast" chip in the sticky toolbar + the explainer card above the results */
.bkk-ai-kicker {display: flex; align-items: center; gap: .6rem; margin: .15rem 0 .4rem; font-size: .82rem; color: rgba(245,245,247,.62); flex-wrap: wrap;}
.bkk-ai-chip {display: inline-flex; align-items: center; gap: .3rem; padding: .12rem .65rem; border-radius: 999px; font-weight: 600;
  font-size: .76rem; letter-spacing: .06em; text-transform: uppercase; color: #1C1C1E;
  background: linear-gradient(90deg, #D4A574, #E6C77F); box-shadow: 0 2px 10px rgba(212,165,116,.3);}
/* ⓘ after the AI line: hover / focus shows the explanation. Opens downward (the toolbar sits at the top of the screen). */
.bkk-ai-i {position: relative; display: inline-grid; place-items: center; width: 1.35rem; height: 1.35rem; border-radius: 50%;
  font-size: .9rem; color: rgba(245,245,247,.7); cursor: help; outline: none; transition: color .18s ease, background .18s ease;}
.bkk-ai-i:hover, .bkk-ai-i:focus-visible {color: #D4A574; background: rgba(212,165,116,.14);}
.bkk-ai-i:hover::after, .bkk-ai-i:focus-visible::after {
  content: attr(data-tip); position: absolute; left: -1rem; top: calc(100% + 10px); z-index: 60; width: 27rem; max-width: 80vw;
  white-space: pre-line; background: #F5F5F7; color: #1C1C1E; font-size: .86rem; line-height: 1.5; padding: .75rem .9rem;
  border-radius: 14px; box-shadow: 0 10px 28px rgba(0,0,0,.45); text-align: left; font-weight: 400;
}
/* Map layer switches (Rain / Traffy reports): a glass capsule in the live map's top-right corner holding two
   equal pills, each with its own on/off switch. A pill that is on gets the gold tint used by the segmented controls. */
.st-key-mapfs-live {gap: 0 !important;}
.st-key-t1-layers {
  position: absolute !important; top: .6rem; right: .6rem; z-index: 6; width: auto !important;
  gap: 3px !important; padding: 3px !important; border-radius: 999px; align-items: stretch !important;
  background: rgba(20,20,22,.72); backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
  border: 1px solid rgba(255,255,255,.1); box-shadow: 0 6px 18px rgba(0,0,0,.35);
}
.st-key-t1-layers [data-testid="stElementContainer"] {display: flex; align-items: stretch; height: auto !important;}
.st-key-t1-layers [data-testid="stCheckbox"] {
  margin: 0 !important; padding: 0 .9rem 0 .7rem; height: 2.1rem; display: flex; align-items: center;
  border-radius: 999px; transition: background .2s ease, box-shadow .2s ease; cursor: pointer;
}
.st-key-t1-layers [data-testid="stCheckbox"]:hover {background: rgba(255,255,255,.06);}
.st-key-t1-layers [data-testid="stCheckbox"]:has(input:checked) {background: rgba(212,165,116,.18); box-shadow: inset 0 0 0 1px rgba(212,165,116,.45);}
.st-key-t1-layers label {align-items: center !important; gap: 0; min-height: 0; background: transparent !important; outline: none !important;}
.st-key-t1-layers label > div:first-child {margin: 0 !important;}
.st-key-t1-layers [data-testid="stWidgetLabel"] {min-height: 0; align-items: center;}
.st-key-t1-layers [data-testid="stCheckbox"] p {font-size: .85rem !important; line-height: 1; color: rgba(245,245,247,.62); white-space: nowrap; transition: color .2s ease;}
.st-key-t1-layers [data-testid="stCheckbox"]:has(input:checked) p {color: #F5F5F7;}
.st-key-t1-layers [data-testid="stCheckbox"] [data-testid="stIconMaterial"] {font-size: 1.05rem; vertical-align: -3px; margin-right: .1rem;}
/* Traffy report dialog: reporter / after photos side by side at a modest height */
[data-testid="stDialog"] [data-testid="stImage"] img {max-height: 300px; object-fit: cover;}
/* Traffy report list: scrollable cards, full description wraps */
.bkk-replist {max-height: 340px; overflow-y: auto; display: flex; flex-direction: column; gap: .5rem; padding-right: .3rem;
  overscroll-behavior: contain;}
.bkk-rep {background: #3A3A3D; border-radius: 14px; padding: .6rem .8rem;}
.bkk-rep-top {display: flex; align-items: center; gap: .5rem; flex-wrap: wrap; font-size: .9rem;}
.bkk-rep-dot {width: .55rem; height: .55rem; border-radius: 50%; flex: none;}
.bkk-rep-meta {font-size: .78rem; opacity: .6; margin-left: auto;}
.bkk-rep-desc {font-size: .85rem; opacity: .82; margin-top: .3rem; line-height: 1.45; white-space: normal; overflow-wrap: anywhere;}
/* Legends under the live map: rain colour bar (radar style) and Traffy pin key */
.bkk-maplegends {display: flex; flex-wrap: wrap; gap: .5rem 1.4rem; align-items: center; margin: .45rem .2rem 0; min-height: 26px;}
.bkk-rainbar {display: flex; align-items: center; gap: .6rem; font-size: .8rem;}
.bkk-rainbar-lbl {opacity: .7; white-space: nowrap;}
.bkk-rainbar-track {width: 220px;}
.bkk-rainbar-grad {height: 8px; border-radius: 999px;}
.bkk-rainbar-ticks {display: flex; justify-content: space-between; font-size: .66rem; opacity: .6; margin-top: 1px;}
.bkk-rainbar-max {opacity: .6; white-space: nowrap;}
.bkk-pinkey {display: inline-flex; align-items: center; gap: .35rem; opacity: .85;}
.bkk-pinkey i {width: .55rem; height: .55rem; border-radius: 50%; display: inline-block; opacity: .8;}
.bkk-rep-dot.sq, .bkk-pinkey i.sq {border-radius: 1px;}
.bkk-rep-dot.tri, .bkk-pinkey i.tri {border-radius: 0; width: .7rem; clip-path: polygon(50% 0, 100% 100%, 0 100%);}
.st-key-campick {background: #2C2C2E; border: 1px solid rgba(255,255,255,.08); border-radius: 22px; padding: .75rem .8rem .8rem !important; gap: .55rem !important;}
.st-key-campick [data-baseweb="select"] > div {background: #3A3A3D; border: none;}
/* Image-mode toggle floats on the camera frame; frame keeps a fixed 11:9 box so switching never shifts layout */
.st-key-imgwrap {position: relative; gap: 0 !important;}
/* No fade wrappers inside the frame box: they create stacking contexts that would cover the toggle */
.st-key-imgwrap [data-testid="stLayoutWrapper"], .st-key-imgwrap [data-testid="stElementContainer"] {animation: none !important;}
.st-key-imgwrap [data-testid="stImage"] img {aspect-ratio: 11 / 9; object-fit: cover; width: 100%;}
.st-key-imgtoggle {position: absolute !important; top: .55rem; right: .55rem; z-index: 5; width: auto !important;}
.st-key-imgtoggle [data-testid="stButtonGroup"] > div {background: rgba(20,20,22,.6); border-color: rgba(255,255,255,.1);}
.st-key-imgtoggle [data-testid="stButtonGroup"] button {min-height: 1.8rem !important; padding: 0 .8rem !important;}
.st-key-imgtoggle [data-testid="stButtonGroup"] button p {font-size: .8rem !important;}
/* Large equal tiles inside the AI / Traffy cards */
.bkk-stats-lg {gap: .75rem; margin: .7rem 0 .8rem;}
.bkk-stats-lg .bkk-stat {padding: .95rem 1.1rem 1rem; min-height: 7.4rem; display: flex; flex-direction: column;}
.bkk-stats-lg .bkk-stat-lbl {font-size: .88rem; opacity: .7; white-space: nowrap;}
.bkk-stats-lg .bkk-stat-val {font-size: 2.3rem; margin-top: .25rem; flex: 1;}
.bkk-stats-lg .bkk-stat-sub {font-size: .88rem; font-weight: 500;}
/* AI / Traffy cards: same skeleton (title, info line, 3 tiles, one expandable row) so they line up;
   aligned to the top so opening one card never stretches the other */
[data-testid="stHorizontalBlock"]:has(.st-key-sec-ai) {align-items: flex-start;}
.bkk-stat[data-tip] {position: relative; cursor: help;}
.bkk-stat[data-tip]:hover::after {
  content: attr(data-tip); position: absolute; left: 0; right: 0; bottom: calc(100% + 8px); z-index: 50;
  background: #F5F5F7; color: #1C1C1E; font-size: .82rem; font-weight: 400; line-height: 1.4; padding: .6rem .75rem;
  border-radius: 12px; box-shadow: 0 8px 24px rgba(0,0,0,.4); min-width: 14rem;
}
/* Trip planner: ranked bottleneck list beside the route map */
.bkk-ranks {background: #2C2C2E; border: 1px solid rgba(255,255,255,.08); border-radius: 22px; padding: 1.1rem 1.1rem .6rem; min-height: 470px;}
.bkk-ranks .bkk-sec {margin-bottom: .7rem;}
.bkk-rank {display: flex; align-items: center; gap: .8rem; padding: .7rem .2rem; border-top: 1px solid rgba(255,255,255,.06);}
.bkk-rank-n {flex: none; width: 1.9rem; height: 1.9rem; border-radius: 50%; display: inline-flex; align-items: center; justify-content: center;
  color: #1C1C1E; font-weight: 700; font-size: .95rem;}
.bkk-rank-body {flex: 1; min-width: 0;}
.bkk-rank-name {font-size: .98rem; font-weight: 500; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.bkk-rank-sub {font-size: .8rem; opacity: .6; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.bkk-rank-score {font-size: 1.6rem; font-weight: 700; flex: none;}
/* Map fullscreen button — mirrors Streamlit's element toolbar (st.image): 24px icon button, top-right,
   45px above the element, shown on hover */
[class*="st-key-mapfs-"] {position: relative; overflow: visible !important;}
.bkk-fs-bar {
  position: absolute; top: -45px; right: 0; padding: 8.5px 0 8.5px 8.5px; z-index: 20;
  opacity: 0; transition: opacity .2s ease; pointer-events: none;
}
[class*="st-key-mapfs-"]:hover > .bkk-fs-bar, .bkk-fs-bar:focus-within {opacity: 1; pointer-events: auto;}
.bkk-fs-btn {
  /* exact values measured from Streamlit's stElementToolbarButtonContainer + elementToolbar button */
  display: inline-flex; align-items: center; justify-content: center; box-sizing: border-box;
  width: 32.3px; height: 32.3px; padding: 8.5px; border: none; border-radius: 14px;
  background: rgb(35, 35, 37); box-shadow: rgba(0, 0, 0, .2) 1px 2px 8px 0px;
  color: #F5F5F7; cursor: pointer; line-height: 1; transition: color .15s ease;
}
.bkk-fs-btn:hover {color: #D4A574;}
.bkk-fs-btn svg {width: 15.3px; height: 15.3px;}
/* Fullscreen state: pinned over the whole viewport on the app background */
.bkk-fs-on {
  position: fixed !important; inset: 0 !important; z-index: 1000100 !important; margin: 0 !important;
  width: 100vw !important; height: 100vh !important; max-width: none !important;
  background: #1C1C1E; padding: 3.25rem 1.5rem 1.5rem !important; box-sizing: border-box;
}
.bkk-fs-on > .bkk-fs-bar {top: .6rem; right: .9rem; opacity: 1; pointer-events: auto;}
/* Streamlit pins the chart wrapper to the figure's original height; let it grow with the screen */
.bkk-fs-on [data-testid="stElementContainer"], .bkk-fs-on [data-testid="stFullScreenFrame"],
.bkk-fs-on [data-testid="stPlotlyChart"], .bkk-fs-on [data-testid="stPlotlyChart"] > div {
  height: calc(100vh - 76px) !important; max-height: none !important; overflow: visible !important;
}
body.bkk-fs-lock {overflow: hidden;}
/* Road-type cards */
/* One grid for all four cards → equal heights; wraps to 2×2 / 1 column on narrow screens */
.bkk-types {display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 1rem; margin: .2rem 0 1.2rem;}
.bkk-type {
  background: #2C2C2E; border: 1px solid rgba(255,255,255,.08); border-radius: 22px;
  padding: 1.15rem 1.25rem 1rem; display: flex; flex-direction: column;
}
.bkk-type-head {display: flex; align-items: center; gap: .55rem; min-height: 2.8em;}
.bkk-type-dot {flex: none; width: .65rem; height: .65rem; border-radius: 50%; background: var(--tone);}
.bkk-type-name {font-weight: 600; font-size: 1rem; line-height: 1.35;}
.bkk-type-big {font-size: 2.6rem; font-weight: 700; line-height: 1.05; color: var(--tone); margin-top: .9rem; letter-spacing: -.01em;}
.bkk-type-lbl {font-size: .9rem; line-height: 1.4; color: rgba(245,245,247,.62); margin-top: .25rem; min-height: 2.8em;}
.bkk-type-foot {margin-top: auto; padding-top: .75rem; border-top: 1px solid rgba(255,255,255,.07);
  font-size: .82rem; color: rgba(245,245,247,.5);}
/* Section title a step above st.subheader */
.bkk-sec-title {font-family: "EB Garamond", "Noto Serif Thai", serif; font-size: 2.05rem; font-weight: 600; line-height: 1.2; letter-spacing: -.01em; margin: 1.2rem 0 .1rem;}
/* Road-type comparison table */
.bkk-cmp {width: 100%; border-collapse: separate; border-spacing: 0; font-size: .92rem;
  background: #2C2C2E; border: 1px solid rgba(255,255,255,.08); border-radius: 22px; overflow: visible;}
.bkk-cmp th {font-weight: 600; font-size: .86rem; color: rgba(245,245,247,.92); text-align: left; padding: .75rem .8rem .35rem; border: none;}
.bkk-cmp th.grp {font-size: .76rem; font-weight: 600; letter-spacing: .05em; text-transform: uppercase; color: #E8C9A6; padding-bottom: 0;}
.bkk-cmp td {padding: .6rem .8rem; border: none; border-top: 1px solid rgba(255,255,255,.06); vertical-align: middle;}
.bkk-cmp td.type {font-weight: 600; white-space: nowrap;}
.bkk-cmp td.type i {display: inline-block; width: .6rem; height: .6rem; border-radius: 50%; margin-right: .5rem; background: var(--tone);}
/* Non-top values recede; the highest per column stands out (bright, bold, larger, full-colour bar) */
.bkk-cmp .v {color: rgba(245,245,247,.38); font-variant-numeric: tabular-nums;}
.bkk-cmp .v.top {color: #FFFFFF; font-weight: 800; font-size: 1.12rem;}
.bkk-cmp .bar {height: 5px; border-radius: 99px; background: rgba(255,255,255,.05); margin-top: .3rem;}
.bkk-cmp .bar > div {height: 100%; border-radius: 99px; background: var(--tone); opacity: .25;}
.bkk-cmp .bar > div.top {opacity: 1; box-shadow: 0 0 8px var(--tone);}
/* (i) info icon in a table header, with a hover / focus tooltip that opens downward into the table */
.bkk-tip {position: relative; display: inline-flex; align-items: center; justify-content: center; width: 1rem; height: 1rem;
  margin-left: .3rem; border-radius: 50%; border: 1px solid rgba(245,245,247,.7); color: rgba(245,245,247,.92);
  font-size: .68rem; font-weight: 700; line-height: 1; text-transform: none; cursor: help; vertical-align: 1px;}
.bkk-tip:hover, .bkk-tip:focus {border-color: #D4A574; color: #E8C9A6; outline: none;}
.bkk-tip::after {content: attr(data-tip); position: absolute; top: calc(100% + 8px); left: 50%; transform: translateX(-50%);
  width: 17rem; padding: .6rem .75rem; border-radius: 12px; background: #1C1C1E; border: 1px solid rgba(255,255,255,.14);
  box-shadow: 0 8px 24px rgba(0,0,0,.45); color: rgba(245,245,247,.9); font-family: inherit; font-size: .8rem; font-weight: 400; line-height: 1.45;
  font-style: normal; letter-spacing: 0; text-align: left; white-space: normal; z-index: 20;
  opacity: 0; visibility: hidden; pointer-events: none; transition: opacity .12s;}
.bkk-tip:hover::after, .bkk-tip:focus::after {opacity: 1; visibility: visible;}
/* "All cameras" section */
.st-key-allcams {gap: 1.1rem !important; padding-top: .3rem;}
/* Camera detail */
.st-key-campanel {background: #2C2C2E; border: 1px solid rgba(255,255,255,.08); border-radius: 22px; padding: 1.1rem 1.1rem .6rem !important; margin-top: .2rem;}
.st-key-campanel [data-testid="stExpander"] details {background: #353538;}
.bkk-cam-title {font-family: "EB Garamond", "Noto Serif Thai", serif; font-size: 1.85rem; line-height: 1.12; margin: 0;}
.bkk-cam-sub {opacity: .58; font-size: .9rem; margin: .35rem 0 .2rem;}
.bkk-stats {display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .55rem; margin: .5rem 0 .3rem;}
.bkk-stat {background: #3A3A3D; border-radius: 16px; padding: .7rem .85rem .75rem;}
.bkk-stat-lbl {font-size: .8rem; opacity: .62; letter-spacing: .01em;}
.bkk-stat-val {font-size: 1.75rem; font-weight: 650; line-height: 1.2; margin-top: .15rem;}
.bkk-stat-sub {font-size: .82rem; opacity: .7; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
/* AI forecast & Traffy cards below the map */
.st-key-sec-ai, .st-key-sec-traffy {background: #2C2C2E; border-color: rgba(255,255,255,.08) !important; border-radius: 22px; padding: 1.2rem 1.35rem !important;}
.st-key-sec-ai [data-testid="stMetric"], .st-key-sec-traffy [data-testid="stMetric"] {background: #3A3A3D; border: none !important; border-radius: 16px; padding: .7rem .9rem !important;}
.st-key-sec-ai [data-testid="stMetricValue"], .st-key-sec-traffy [data-testid="stMetricValue"] {font-size: 1.9rem !important;}
.st-key-sec-ai [data-testid="stExpander"] details, .st-key-sec-traffy [data-testid="stExpander"] details {background: #353538;}
.bkk-sec {font-family: "EB Garamond", "Noto Serif Thai", serif; font-size: 1.9rem; font-weight: 500; line-height: 1.1; margin: 0 0 .2rem;}
.bkk-sec small {font-family: Figtree, K2D, sans-serif; font-size: .9rem; opacity: .6; font-weight: 400; margin-left: .4rem;}
/* Second line under a section title (e.g. "Avoid · 17:30 in rain" under the Top-5 list title) */
.bkk-sec-sub {font-size: .92rem; color: rgba(245,245,247,.6); margin: .1rem 0 .5rem;}
/* Rain & AI: filter panels and chart cards */
.st-key-acc-filters, [class*="st-key-card-"] {
  background: #2C2C2E; border: 1px solid rgba(255,255,255,.08); border-radius: 22px; padding: 1.1rem 1.35rem 1.2rem !important; margin-bottom: 1.2rem;
}
.st-key-acc-filters [data-baseweb="select"] > div,
.st-key-acc-filters [data-testid="stPopover"] button {background: #3A3A3D; border: none;}
.st-key-wi-filters {padding: .6rem 1.1rem .75rem !important; margin-bottom: 1.1rem;}
.st-key-wi-filters [data-testid="stButtonGroup"] > div {flex-wrap: nowrap; width: max-content;}
/* Time slider fills the row but never gets too short to drag; keep its thumb clear of the edges */
.st-key-wi-filters .st-key-t3_sim_hr {min-width: 200px; padding: 0 .5rem;}
.st-key-wi-filters .st-key-t3_sim_rain {padding: 0 .5rem;}
/* Rain what-if: hint above the area map, and the 2×2 result cards beside it */
.bkk-area-hint {font-size: .9rem; line-height: 1.45; color: rgba(245,245,247,.62);}
.bkk-types-2 {grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .75rem; margin: 0 0 .8rem;}
.bkk-types-2 .bkk-type {padding: .95rem 1.05rem .85rem;}
.bkk-types-2 .bkk-type-head {min-height: 0;}
.bkk-types-2 .bkk-type-name {font-size: .92rem;}
.bkk-types-2 .bkk-type-big {font-size: 2.3rem; margin-top: .55rem;}
.bkk-types-2 .bkk-type-lbl {min-height: 0; font-size: .95rem; color: rgba(245,245,247,.78);}
.bkk-types-2 .bkk-type-foot {font-size: .8rem; line-height: 1.4;}
@media (max-width: 1100px) {.bkk-types-2 {grid-template-columns: 1fr;}}
/* Value roll (see _ROLL_JS): real text goes transparent, an overlay slides old → new */
.bkk-rolling {position: relative; -webkit-text-fill-color: transparent;}
.bkk-roll {position: absolute; overflow: hidden; pointer-events: none; -webkit-text-fill-color: currentColor;}
.bkk-roll-num {white-space: pre;}
.bkk-roll-c {display: inline-block; white-space: pre;}
.bkk-roll-col, .bkk-roll-text {position: relative; overflow: hidden; vertical-align: top;}
.bkk-roll-text {display: block;}
.bkk-roll-g {visibility: hidden;}
.bkk-roll-o, .bkk-roll-n {position: absolute; left: 0; top: 0; right: 0; white-space: inherit;
  animation-duration: .5s; animation-timing-function: cubic-bezier(.22,.9,.24,1); animation-fill-mode: both;}
.bkk-roll-o.bkk-roll-up {animation-name: bkkRollOutUp;}
.bkk-roll-n.bkk-roll-up {animation-name: bkkRollInUp;}
.bkk-roll-o.bkk-roll-down {animation-name: bkkRollOutDown;}
.bkk-roll-n.bkk-roll-down {animation-name: bkkRollInDown;}
@keyframes bkkRollOutUp {from {transform: translateY(0); opacity: 1;} to {transform: translateY(-100%); opacity: 0;}}
@keyframes bkkSwap {from {opacity: 0; transform: translateY(5px);} to {opacity: 1; transform: none;}}
.bkk-swap {animation: bkkSwap .38s cubic-bezier(.22,.9,.24,1);}
@keyframes bkkRollInUp {from {transform: translateY(100%); opacity: 0;} to {transform: translateY(0); opacity: 1;}}
@keyframes bkkRollOutDown {from {transform: translateY(0); opacity: 1;} to {transform: translateY(100%); opacity: 0;}}
@keyframes bkkRollInDown {from {transform: translateY(-100%); opacity: 0;} to {transform: translateY(0); opacity: 1;}}
.bkk-types-3 {grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); margin-bottom: 1.6rem;}
.bkk-types-3 .bkk-type-head {min-height: 0;}
.bkk-types-3 .bkk-type-lbl {min-height: 0; font-size: 1rem; color: rgba(245,245,247,.78);}
/* Chosen junction, in large type above the results */
.bkk-place {margin: .2rem 0 1.1rem; animation: bkkFadeUp .4s ease backwards;}
/* The big area name in the rain simulator ("All 100 cameras") needs air above itself. */
.bkk-place-wi .bkk-place-name {margin-top: 1.5rem;}
.bkk-place-kicker {font-size: .76rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: #D4A574;}
.bkk-place-name {font-family: "EB Garamond", "Noto Serif Thai", serif; font-size: 2.6rem; font-weight: 600; line-height: 1.12; letter-spacing: -.01em; margin-top: .1rem;}
.bkk-place-sub {font-size: .95rem; color: rgba(245,245,247,.6); margin-top: .3rem;}
/* 'ⓘ How it works' chip under a chart: hover to read the method */
.bkk-how-row {margin: .1rem 0 0;}
.bkk-how {position: relative; display: inline-flex; align-items: center; gap: .35rem; cursor: help;
  font-size: .86rem; color: rgba(245,245,247,.62); padding: .3rem .8rem; border-radius: 999px;
  background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.1); transition: color .18s ease, border-color .18s ease;}
.bkk-how:hover {color: #F5F5F7; border-color: rgba(212,165,116,.6);}
.bkk-how:hover::after {
  content: attr(data-tip); position: absolute; left: 0; bottom: calc(100% + 10px); z-index: 60; width: 25rem; max-width: 80vw;
  white-space: pre-line; background: #F5F5F7; color: #1C1C1E; font-size: .86rem; line-height: 1.5; padding: .75rem .9rem;
  border-radius: 14px; box-shadow: 0 10px 28px rgba(0,0,0,.45);
}
/* Model accuracy → camera frames: label row above each picture */
.bkk-frame-tag {display: flex; align-items: baseline; justify-content: space-between; margin: .2rem 0 .45rem;}
.bkk-frame-tag b {font-size: 1.05rem; font-weight: 600;}
.bkk-frame-tag span {font-size: .88rem; color: rgba(245,245,247,.55);}
.st-key-accframes .bkk-tiles {grid-template-columns: repeat(4, minmax(0, 1fr));}
.st-key-accframes .bkk-tile {padding: .6rem .7rem;}
.st-key-accframes .bkk-tile-lbl {font-size: .76rem; white-space: nowrap;}
.st-key-accframes .bkk-tile:hover::after {min-width: 15rem;}
/* Frame-detail tiles with hover explanations */
.bkk-frame {margin: .2rem 0 .3rem;}
.bkk-frame-head {display: flex; justify-content: space-between; font-size: .85rem; opacity: .7; margin-bottom: .5rem;}
.bkk-tiles {display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .5rem;}
.bkk-tile {position: relative; background: #3A3A3D; border-radius: 14px; padding: .6rem .8rem; cursor: help;}
.bkk-tile-lbl {font-size: .82rem; opacity: .72;}
.bkk-i {opacity: .55; font-size: .75rem;}
.bkk-tile-val {font-size: 1.5rem; font-weight: 650; line-height: 1.2;}
.bkk-tile-sub {font-size: .78rem; opacity: .55;}
.bkk-tile:hover::after {
  content: attr(data-tip); position: absolute; left: 0; right: 0; bottom: calc(100% + 8px); z-index: 50;
  background: #F5F5F7; color: #1C1C1E; font-size: .82rem; line-height: 1.4; padding: .6rem .75rem;
  border-radius: 12px; box-shadow: 0 8px 24px rgba(0,0,0,.4);
}
.bkk-frame-veh {font-size: .9rem; opacity: .85; margin-top: .55rem;}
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
  [data-testid="stMarkdownContainer"] div[style*="border-radius"], .bkk-tile, .bkk-kpi, .bkk-stat, .bkk-ranks, .bkk-type, .bkk-cmp,
  .st-key-wi-filters, .st-key-acc-filters, [class*="st-key-card-"], .st-key-campick, .st-key-campanel, .st-key-sec-ai, .st-key-sec-traffy {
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
    with right, st.container(key="langsw"):
        st.segmented_control(
            "Language",
            ["en", "th"],
            default="en",
            required=True,
            format_func=lambda code: "EN" if code == "en" else "ไทย",
            key="app_lang",
            label_visibility="collapsed",
        )


def _main_tabs(groups: dict[str, list[st.Page]], current: st.Page) -> list[st.Page]:
    """Four large tabs. Each opens the sub-page last viewed in that group. Returns the active group's pages."""
    last: dict[int, str] = st.session_state.setdefault("_last_subpage", {})
    icons = (":material/traffic:", ":material/route:", ":material/thunderstorm:", ":material/videocam:")
    active: list[st.Page] = []
    cur_idx = next((gi for gi, pages in enumerate(groups.values()) if any(pg.url_path == current.url_path for pg in pages)), 0)
    prev_idx = st.session_state.get("_prev_tab", cur_idx)
    st.session_state["_prev_tab"] = cur_idx
    # How many tab widths the active pill travels from (negative = came from the left).
    st.markdown(f"<style>.st-key-maintabs {{--d: {prev_idx - cur_idx};}}</style>", unsafe_allow_html=True)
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


# Sliding "thumb" behind the active option of every segmented control (language switch, filters, ...).
# Runs once per browser tab; a MutationObserver re-positions the thumb whenever Streamlit changes the
# active button, so the move animates instead of jumping.
_SEGMENT_JS = """
<script>
(function () {
  // Versioned guard: Streamlit reruns without reloading the browser tab, so an older copy of this script can
  // still be running. A newer version stops it and clears its thumbs instead of being skipped.
  const V = 3;
  if (window.__bkkSegV === V) return;
  if (window.__bkkSegObs) window.__bkkSegObs.disconnect();
  document.querySelectorAll('.bkk-seg-pill').forEach((t) => t.remove());
  document.querySelectorAll('[data-testid="stButtonGroup"]').forEach((g) => { delete g.__bkkSegKey; });
  window.__bkkSegV = V; window.__bkkSeg = true;
  // Streamlit marks the selected option with data-testid="stBaseButton-segmented_controlActive".
  const ACTIVE = 'button[data-testid$="Active"], button[aria-checked="true"]';
  // Last thumb box per control, so a control Streamlit re-mounts on rerun still slides from where it was.
  const memo = new Map();
  function gid(group) {
    let el = group, k = '';
    while (el && el !== document.body) {
      const c = Array.from(el.classList || []).find((x) => x.startsWith('st-key-'));
      if (c) { k = c; break; }
      el = el.parentElement;
    }
    const lbl = group.querySelector('[data-testid="stWidgetLabel"]');
    return location.pathname + '|' + (k || (lbl ? lbl.textContent : ''));
  }
  function box(active) {
    return {x: active.offsetLeft, y: active.offsetTop, w: active.offsetWidth, h: active.offsetHeight};
  }
  function set(thumb, b) {
    thumb.style.width = b.w + 'px'; thumb.style.height = b.h + 'px';
    thumb.style.transform = 'translate(' + b.x + 'px,' + b.y + 'px)';
  }
  function place(group, animate) {
    const row = group.querySelector(':scope > div[data-baseweb="button-group"], :scope > div'); if (!row) return;
    const id = gid(group);
    let thumb = row.querySelector(':scope > .bkk-seg-pill');
    const active = row.querySelector(ACTIVE);
    if (!thumb) {
      thumb = document.createElement('span'); thumb.className = 'bkk-seg-pill'; row.prepend(thumb);
      // Re-fit (without animating) only when the track really changes size: the observer also fires once on
      // attach, and snapping then would cancel the slide below.
      let size = row.offsetWidth + 'x' + row.offsetHeight;
      new ResizeObserver(() => {
        const now = row.offsetWidth + 'x' + row.offsetHeight; if (now === size) return; size = now;
        const a = row.querySelector(ACTIVE); if (!a) return;
        thumb.style.transition = 'none'; set(thumb, box(a)); void thumb.offsetWidth; thumb.style.transition = '';
        memo.set(gid(group), box(a));
      }).observe(row);
      // Fresh element: start from the remembered spot (if any) so the move below animates.
      const prev = memo.get(id);
      thumb.style.transition = 'none';
      if (prev && active) { set(thumb, prev); thumb.style.opacity = '1'; animate = true; } else animate = false;
      void thumb.offsetWidth; thumb.style.transition = '';
    }
    if (!active) { thumb.style.opacity = '0'; return; }
    const b = box(active);
    if (!animate) thumb.style.transition = 'none';
    set(thumb, b); thumb.style.opacity = '1';
    if (!animate) { void thumb.offsetWidth; thumb.style.transition = ''; }
    memo.set(id, b);
  }
  function scan() {
    document.querySelectorAll('[data-testid="stButtonGroup"]').forEach(function (g) {
      const a = g.querySelector(ACTIVE); const key = a ? a.textContent : '';
      const row = g.querySelector(':scope > div[data-baseweb="button-group"], :scope > div');
      const fresh = !row || !row.querySelector(':scope > .bkk-seg-pill');
      if (fresh || g.__bkkSegKey !== key) { place(g, !fresh); g.__bkkSegKey = key; }
    });
  }
  let queued = false;
  window.__bkkSegObs = new MutationObserver(function () {
    if (queued) return; queued = true; requestAnimationFrame(function () { queued = false; scan(); });
  });
  window.__bkkSegObs.observe(document.body, {subtree: true, childList: true, attributes: true, attributeFilter: ['data-testid', 'aria-checked', 'data-selected']});
  scan();
})();
</script>
"""

# Values marked `data-roll="<key>" data-v="<text>"` slide when they change between reruns: up when the number
# goes up, down when it goes down. Pure numbers roll digit by digit (only the digits that changed); other text
# slides as one line. `<key>:lbl`-style keys follow the direction of `<key>`. The animation is an overlay on
# top of the (transparent) real text, so the nodes React owns are never touched.
_ROLL_JS = """
<script>
(function () {
  if (window.__bkkRoll) return; window.__bkkRoll = true;
  const last = new Map(), dirs = new Map();
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
  const NUM = /^[+\\-\\u2212]?\\d[\\d.,]*%?$/;
  const num = (s) => { const m = String(s).replace('\\u2212', '-').match(/[-+]?\\d+(?:[.,]\\d+)?/); return m ? parseFloat(m[0].replace(',', '.')) : NaN; };
  function span(cls, text) { const e = document.createElement('span'); e.className = cls; e.textContent = text; return e; }
  function clear(el) {
    if (el.__bkkRoll) { el.__bkkRoll.remove(); el.__bkkRoll = null; }
    clearTimeout(el.__bkkRollT); el.classList.remove('bkk-rolling');
  }
  function slidePair(box, oldT, newT, dir, delay) {
    const o = span('bkk-roll-o bkk-roll-' + dir, oldT), n = span('bkk-roll-n bkk-roll-' + dir, newT);
    o.style.animationDelay = n.style.animationDelay = delay + 'ms';
    box.append(o, n);
  }
  function animate(el, oldV, newV, dir) {
    clear(el);
    const cs = getComputedStyle(el);
    const ov = document.createElement('span'); ov.className = 'bkk-roll'; ov.setAttribute('aria-hidden', 'true');
    ov.style.top = cs.paddingTop; ov.style.left = cs.paddingLeft; ov.style.right = cs.paddingRight; ov.style.bottom = cs.paddingBottom;
    let maxDelay = 0;
    if (NUM.test(newV) && NUM.test(oldV)) {
      ov.classList.add('bkk-roll-num');
      const pad = Math.max(oldV.length, newV.length);
      const o = oldV.padStart(pad, ' '), n = newV.padStart(pad, ' ');
      const lead = pad - newV.length;
      for (let i = lead; i < pad; i++) {
        if (o[i] === n[i]) { ov.append(span('bkk-roll-c', n[i])); continue; }
        const col = span('bkk-roll-c bkk-roll-col', ''); col.append(span('bkk-roll-g', n[i]));
        const d = (pad - 1 - i) * 45; maxDelay = Math.max(maxDelay, d);
        slidePair(col, o[i].trim(), n[i], dir, d); ov.append(col);
      }
    } else {
      const box = span('bkk-roll-text', ''); box.append(span('bkk-roll-g', newV));
      slidePair(box, oldV, newV, dir, 0); ov.append(box);
    }
    el.classList.add('bkk-rolling'); el.append(ov); el.__bkkRoll = ov;
    el.__bkkRollT = setTimeout(() => clear(el), 560 + maxDelay);
  }
  // Text of an element without the roll overlay it may be carrying.
  function ownText(el) {
    let t = '';
    el.childNodes.forEach(function (c) { if (!(c.classList && c.classList.contains('bkk-roll'))) t += c.textContent; });
    return t.trim();
  }
  // st.metric: tag value + delta so they roll like the custom cards (key = page + position).
  function tagMetrics() {
    const page = location.pathname;
    document.querySelectorAll('[data-testid="stMetric"]').forEach(function (m, i) {
      [['stMetricValue', ''], ['stMetricDelta', ':d']].forEach(function (p) {
        const el = m.querySelector('[data-testid="' + p[0] + '"]');
        if (!el) return;
        const v = ownText(el);
        el.dataset.roll = page + '#m' + i + p[1];
        if (el.dataset.v !== v) el.dataset.v = v;
      });
    });
  }
  // Captions, headings and plain markdown whose text changes: a quick fade-up instead of an instant swap.
  // (Blocks with their own rolling values are left to the roll.)
  const SWAP = '[data-testid="stCaptionContainer"], [data-testid="stHeading"], [data-testid="stMarkdownContainer"]';
  function swapFade() {
    if (reduce.matches) return;
    document.querySelectorAll('.stMainBlockContainer [data-testid="stElementContainer"]').forEach(function (box) {
      const blk = box.querySelector(SWAP);
      if (!blk || blk.querySelector('[data-roll], .bkk-roll')) return;
      const t = blk.textContent;
      const prev = box.__bkkTxt; box.__bkkTxt = t;
      if (prev === undefined || prev === t) return;
      blk.classList.remove('bkk-swap'); void blk.offsetWidth; blk.classList.add('bkk-swap');
    });
  }
  function scan() {
    tagMetrics();
    swapFade();
    const els = Array.from(document.querySelectorAll('[data-roll]'));
    els.sort((a, b) => a.dataset.roll.includes(':') - b.dataset.roll.includes(':'));
    for (const el of els) {
      const k = el.dataset.roll, v = el.dataset.v;
      if (v === undefined || el.__bkkShown === v) continue;
      el.__bkkShown = v;
      const prev = last.get(k); last.set(k, v);
      if (prev === undefined || prev === v || reduce.matches) { clear(el); continue; }
      const base = k.split(':')[0];
      let dir;
      if (base !== k && dirs.has(base)) dir = dirs.get(base);
      else { const a = num(prev), b = num(v); dir = (!isNaN(a) && !isNaN(b) && b < a) ? 'down' : 'up'; }
      if (base === k) dirs.set(k, dir);
      animate(el, prev, v, dir);
    }
  }
  let queued = false;
  new MutationObserver(function () {
    if (queued) return; queued = true; requestAnimationFrame(function () { queued = false; scan(); });
  }).observe(document.body, {subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ['data-v']});
  scan();
})();
</script>
"""

# Fullscreen button for the maps, matching Streamlit's own st.image fullscreen button (same icon, size,
# position and hover behaviour). Plotly charts get no Streamlit fullscreen toolbar, so we add one: the map's
# container is pinned over the viewport and Plotly is re-laid-out to the screen height (and back on close).
_MORPH_JS = """
<script>
// Streamlit remounts a Plotly chart whenever its figure changes, so Plotly's own transitions never run.
// When a chart is replaced in the same spot, start the new one from the old values and animate to the new ones
// (line / bar charts with the same categories). Anything else (maps, heatmaps, different points) fades in.
(function () {
  if (window.__bkkMorph) return; window.__bkkMorph = true;
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
  const BOX = '[data-testid="stElementContainer"]';
  const DUR = 480;
  const arr = (a) => (a == null ? null : Array.from(a));
  const isAxis = (k) => /^[xy]axis\\d*$/.test(k);
  function snap(gd) {
    const fl = gd._fullLayout, fd = gd._fullData;
    if (!fl || !fd || !fd.length) return null;
    const traces = fd.map(function (t) {
      const h = t.orientation === 'h';
      return {type: t.type, visible: t.visible, h: h, cat: arr(h ? t.y : t.x), val: arr(h ? t.x : t.y)};
    });
    const axes = {};
    Object.keys(fl).filter(isAxis).forEach(function (k) {
      if (fl[k] && fl[k].range) axes[k] = {range: fl[k].range.slice(), type: fl[k].type, auto: fl[k].autorange};
    });
    return {traces: traces, axes: axes};
  }
  function morphable(a, b) {
    if (!a || !b || a.traces.length !== b.traces.length) return false;
    for (let i = 0; i < a.traces.length; i++) {
      const o = a.traces[i], n = b.traces[i];
      if ((n.type !== 'scatter' && n.type !== 'bar') || o.type !== n.type || o.h !== n.h || o.visible !== n.visible) return false;
      if (!o.val || !n.val || !o.cat || !n.cat || o.val.length !== n.val.length || o.cat.length !== n.cat.length) return false;
      for (let j = 0; j < n.cat.length; j++) if (String(o.cat[j]) !== String(n.cat[j])) return false;
    }
    for (const k in b.axes) if (!a.axes[k] || a.axes[k].type !== b.axes[k].type) return false;
    return true;
  }
  function fadeIn(gd) {
    gd.style.transition = 'opacity .38s ease'; gd.style.opacity = '1';
    setTimeout(function () { gd.style.transition = ''; }, 420);
  }
  function morph(gd, from, to) {
    if (!window.Plotly || !morphable(from, to)) { fadeIn(gd); return Promise.resolve(); }
    const idx = to.traces.map(function (_, i) { return i; });
    const key = (t) => (t.h ? 'x' : 'y');
    const startData = {}, startLayout = {}, endLayout = {};
    to.traces.forEach(function (t, i) { (startData[key(t)] = startData[key(t)] || [])[i] = from.traces[i].val; });
    for (const k in to.axes) { startLayout[k + '.range'] = from.axes[k].range; endLayout[k + '.range'] = to.axes[k].range; }
    // Keys missing for some traces (mixed h / v) are filled with each trace's own new values.
    ['x', 'y'].forEach(function (k) {
      if (!startData[k]) return;
      for (let i = 0; i < idx.length; i++) if (startData[k][i] === undefined) startData[k][i] = key(to.traces[i]) === k ? from.traces[i].val : (k === 'x' ? arr(gd._fullData[i].x) : arr(gd._fullData[i].y));
    });
    return Plotly.update(gd, startData, startLayout, idx).then(function () {
      gd.style.opacity = '1';
      const frame = {data: to.traces.map(function (t) { const d = {}; d[key(t)] = t.val; return d; }), traces: idx, layout: endLayout};
      return Plotly.animate(gd, frame, {transition: {duration: DUR, easing: 'cubic-in-out'}, frame: {duration: DUR, redraw: false}, mode: 'immediate'});
    }).then(function () {
      // Hand the axes back to autorange where the figure asked for it (same range, so nothing moves).
      const back = {};
      for (const k in to.axes) if (to.axes[k].auto === true) back[k + '.autorange'] = true;
      if (Object.keys(back).length) return Plotly.relayout(gd, back);
    }).catch(function () { gd.style.opacity = '1'; });
  }
  function whenReady(gd, cb, tries) {
    if (gd._fullData && gd._fullLayout && gd._fullLayout._size) { requestAnimationFrame(function () { cb(); }); return; }
    if ((tries || 0) > 120) { gd.style.opacity = '1'; return; }
    requestAnimationFrame(function () { whenReady(gd, cb, (tries || 0) + 1); });
  }
  // Each chart keeps a snapshot of what it shows, keyed by its place in the page (Streamlit rebuilds the element
  // box and react-plotly purges the old chart before removing it, so neither can be read at that point).
  const figs = new Map();
  function placeKey(box) {
    const path = [];
    for (let e = box; e && e.parentElement && !e.matches('.stMainBlockContainer'); e = e.parentElement) {
      path.push(Array.prototype.indexOf.call(e.parentElement.children, e));
    }
    return location.pathname + '|' + path.join('.');
  }
  function track(gd, key) {
    const save = function () { if (gd.isConnected && !gd.__bkkMorphing) figs.set(key, snap(gd)); };
    save();
    if (gd.on) ['plotly_restyle', 'plotly_relayout', 'plotly_afterplot'].forEach(function (e) { gd.on(e, save); });
  }
  function adopt(gd) {
    if (gd.__bkkSeen) return;
    gd.__bkkSeen = true;
    const box = gd.closest(BOX);
    if (!box) return;
    const key = placeKey(box);
    const from = figs.get(key);
    figs.delete(key);
    if (!from || reduce.matches || !gd.isConnected) { whenReady(gd, function () { track(gd, key); }); return; }
    gd.style.opacity = '0';  // hidden until it can start from the old values (no flash of the new ones)
    whenReady(gd, function () {
      const to = snap(gd);
      gd.__bkkMorphing = true;
      morph(gd, from, to).then(function () { gd.__bkkMorphing = false; track(gd, key); });
    });
  }
  // Plotly adds the class after the div is inserted, so watch class changes too.
  new MutationObserver(function (muts) {
    muts.forEach(function (m) {
      if (m.type === 'attributes') { if (m.target.matches('.js-plotly-plot')) adopt(m.target); return; }
      m.addedNodes.forEach(function (n) {
        if (!(n instanceof Element)) return;
        if (n.matches('.js-plotly-plot')) adopt(n);
        else n.querySelectorAll('.js-plotly-plot').forEach(adopt);
      });
    });
  }).observe(document.body, {subtree: true, childList: true, attributes: true, attributeFilter: ['class']});
  document.querySelectorAll('.js-plotly-plot').forEach(adopt);
})();
</script>
"""

_MAPFS_JS = """
<script>
(function () {
  if (window.__bkkMapFs) return; window.__bkkMapFs = true;
  const P0 = '\\x3cpath fill="none" d="M0 0h24v24H0V0z">\\x3c/path>';
  const OPEN = P0 + '\\x3cpath d="M7 14H5v5h5v-2H7v-3zm-2-4h2V7h3V5H5v5zm12 7h-3v2h5v-5h-2v3zM14 5v2h3v3h2V5h-5z">\\x3c/path>';
  const CLOSE = P0 + '\\x3cpath d="M5 16h3v3h2v-5H5v2zm3-8H5v2h5V5H8v3zm6 11h2v-3h3v-2h-5v5zm2-11V5h-2v5h5V8h-3z">\\x3c/path>';
  const svg = (p) => '\\x3csvg viewBox="0 0 24 24" aria-hidden="true" focusable="false" fill="currentColor" xmlns="http://www.w3.org/2000/svg">' + p + '\\x3c/svg>';
  const plot = (c) => c.querySelector('.js-plotly-plot');
  const isOn = (c) => c.classList.contains('bkk-fs-on');
  // MapLibre keeps its own viewport size; nudge it after Plotly changes the plot height.
  function resizeMap(g) {
    const sub = g._fullLayout && g._fullLayout.map && g._fullLayout.map._subplot;
    if (sub && sub.map) { sub.map.resize(); setTimeout(() => sub.map.resize(), 120); }
  }
  function fit(c) {
    const g = plot(c); if (!g || !window.Plotly || !g.layout) return;
    const want = isOn(c) ? window.innerHeight - 76 : c.__bkkH;
    if (!want) return;
    if (Math.round(g.layout.height || 0) !== Math.round(want)) {
      window.Plotly.relayout(g, {height: want}).then(() => { window.Plotly.Plots.resize(g); resizeMap(g); });
    } else { window.Plotly.Plots.resize(g); resizeMap(g); }
  }
  function setFs(c, on) {
    const g = plot(c);
    if (on && g && g.layout) c.__bkkH = g.layout.height;
    c.classList.toggle('bkk-fs-on', on);
    document.body.classList.toggle('bkk-fs-lock', on);
    const b = c.querySelector('.bkk-fs-btn');
    b.innerHTML = svg(on ? CLOSE : OPEN);
    b.setAttribute('aria-label', on ? 'Close fullscreen' : 'Fullscreen');
    b.title = on ? 'Close fullscreen' : 'Fullscreen';
    requestAnimationFrame(() => fit(c));
  }
  function attach(c) {
    if (!c.querySelector(':scope > .bkk-fs-bar')) {
      const bar = document.createElement('div'); bar.className = 'bkk-fs-bar';
      bar.innerHTML = '\\x3cbutton type="button" class="bkk-fs-btn" aria-label="Fullscreen" title="Fullscreen">' + svg(OPEN) + '\\x3c/button>';
      bar.querySelector('button').addEventListener('click', (e) => { e.stopPropagation(); setFs(c, !isOn(c)); });
      c.appendChild(bar);
    }
    const g = plot(c);
    if (g && g.on && !g.__bkkHooked) {
      g.__bkkHooked = true;
      // Streamlit re-applies the figure on every rerun (e.g. after clicking a camera); keep it full-screen.
      g.on('plotly_afterplot', () => { if (isOn(c)) fit(c); });
    }
    if (isOn(c)) fit(c);
  }
  const scan = () => document.querySelectorAll('[class*="st-key-mapfs-"]').forEach(attach);
  let q = false;
  new MutationObserver(() => { if (q) return; q = true; requestAnimationFrame(() => { q = false; scan(); }); })
    .observe(document.body, {subtree: true, childList: true});
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') document.querySelectorAll('.bkk-fs-on').forEach((c) => setFs(c, false));
  });
  window.addEventListener('resize', () => document.querySelectorAll('.bkk-fs-on').forEach(fit));
  scan();
})();
</script>
"""

# Larger default chart text for readability.
pio.templates["bkk"] = go.layout.Template(
    layout=dict(
        font=dict(size=14),
        # Legend click isolates that series (shows only it); double-click toggles one off.
        legend=dict(font=dict(size=14), itemclick="toggleothers", itemdoubleclick="toggle"),
    )
)
pio.templates.default = "plotly+bkk"


def main() -> None:
    st.set_page_config(
        page_title="BKK-Pulse",
        page_icon="🚦",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(_CSS, unsafe_allow_html=True)
    st.html(_SEGMENT_JS, unsafe_allow_javascript=True)
    st.html(_MAPFS_JS, unsafe_allow_javascript=True)
    st.html(_ROLL_JS, unsafe_allow_javascript=True)
    st.html(_MORPH_JS, unsafe_allow_javascript=True)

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
            page(lambda: render_live_map(*base), tr("Live map", "แผนที่จราจร"), "live", default=True),
            page(lambda: render_trip_planner(*base, future_bundle=future_bundle), tr("Trip planner", "วางแผนเดินทาง"), "trip"),
        ],
        tr("Main roads", "ถนนสายหลัก"): [
            page(lambda: render_corridor_waves(t4), tr("Rush hours", "ช่วงเวลารถติด"), "corridors"),
            page(lambda: render_tidal_flow(t4), tr("In & out of town", "ขาเข้า–ขาออกเมือง"), "tidal"),
            page(lambda: render_road_types(t4), tr("Road types", "ประเภทถนน"), "road-types"),
        ],
        tr("Rain & AI", "ฝนและฝุ่น"): [
            page(lambda: render_rain_whatif(*ml), tr("Rain what-if", "จำลองพื้นที่ฝนตก"), "what-if"),
            page(lambda: render_rain_air_risk(*ml), tr("Rain & air risk", "ความเสี่ยงของฝนและฝุ่น"), "risk"),
            page(lambda: render_model_accuracy(*ml, future_bundle=future_bundle), tr("Model accuracy", "ความแม่นยำของโมเดล"), "accuracy"),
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
