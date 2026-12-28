"""Look and shared pieces of the interface: colours, styles, charts, formatting, sign-in."""
from __future__ import annotations

import hmac

import pandas as pd
import streamlit as st

# Two hues have a fixed meaning in the whole app: blue is money, orange is risk.
MONEY, RISK = "#338CED", "#E76624"
PAGE, PANEL, LINE = "#161B21", "#1F262E", "#303943"
INK, MUTED, FAINT = "#E9EDF0", "#9BA7B2", "#5C6874"
UP, DOWN, WARN = "#35C24A", "#F07070", "#FBB315"
# Methods compared in the backtest. The portfolio is ink, the reference is grey.
METHOD = {"Current (fixed weights)": INK, "Equal weight": MUTED, "Minimum variance": "#00A888",
          "Max Sharpe": "#D28E05", "Risk parity": "#9887EF"}
SERIES = ["#338CED", "#E76624", "#00A888", "#D28E05", "#E24D8B", "#0AAC23", "#9887EF", "#EB6263"]
FONT = "Archivo, sans-serif"

CSS = f"""
<style>
  .block-container {{ max-width: 1320px; padding-top: 4.6rem; padding-bottom: 4rem; }}
  [data-testid="stMetricValue"], .pm-num {{ font-variant-numeric: tabular-nums; }}
  [data-testid="stMetricLabel"] p {{ color: {MUTED}; font-size: .86rem; }}
  [data-testid="stMetric"] {{ padding: .1rem 0; }}
  [data-testid="stCaptionContainer"] {{ max-width: 78ch; }}
  [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{ color: {MUTED}; opacity: 1; }}
  h2, h3 {{ font-variation-settings: "wdth" 104; }}

  .pm-head {{ display: flex; justify-content: space-between; align-items: flex-end; gap: 1.5rem; flex-wrap: wrap;
      padding-bottom: 1.1rem; margin-bottom: .4rem; border-bottom: 1px solid {LINE}; }}
  .pm-name {{ font-size: 1.05rem; color: {MUTED}; margin-bottom: .15rem; }}
  .pm-value {{ font-size: 3.1rem; line-height: 1; font-weight: 640; font-variation-settings: "wdth" 88;
      font-variant-numeric: tabular-nums; letter-spacing: -.01em; }}
  .pm-change {{ margin-top: .5rem; font-size: 1.05rem; font-variant-numeric: tabular-nums; }}
  .pm-side {{ text-align: right; color: {MUTED}; font-size: .9rem; line-height: 1.5; }}
  .pm-up {{ color: {UP}; }} .pm-down {{ color: {DOWN}; }}

  .pm-item {{ display: grid; grid-template-columns: 1.5rem 1fr; gap: .15rem .55rem; padding: .7rem 0; border-top: 1px solid {LINE}; }}
  .pm-item:first-child {{ border-top: 0; padding-top: .2rem; }}
  .pm-item .ico {{ font-family: 'Material Symbols Rounded'; font-size: 1.2rem; line-height: 1.35; }}
  .pm-item b {{ font-weight: 600; }}
  .pm-item span.d {{ grid-column: 2; color: {MUTED}; font-size: .92rem; }}

  .pm-ledger {{ font-variant-numeric: tabular-nums; }}
  .pm-row {{ display: grid; grid-template-columns: minmax(8rem, 17rem) 1fr 1fr; align-items: center; height: 1.75rem; }}
  .pm-row:not(.h):hover {{ background: {PANEL}; }}
  .pm-row .n {{ overflow: hidden; text-overflow: ellipsis; white-space: nowrap; padding-right: 1rem; }}
  .pm-row .l, .pm-row .r {{ display: flex; align-items: center; gap: .45rem; font-size: .9rem; white-space: nowrap; }}
  .pm-row .l {{ flex-direction: row-reverse; border-right: 1px solid {PAGE}; }} .pm-row .r {{ border-left: 1px solid {PAGE}; }}
  .pm-row i {{ display: block; height: 1.1rem; flex: none; width: calc(var(--w) * 82%); }}
  .pm-row .l i {{ background: {MONEY}; }} .pm-row .r i {{ background: {RISK}; }}
  .pm-row.h {{ font-weight: 600; }} .pm-row.h .l {{ color: #6AABF1; padding-right: .5rem; }} .pm-row.h .r {{ color: #F0874F; padding-left: .5rem; }}

  .pm-split {{ display: flex; height: 26px; gap: 2px; margin: .3rem 0 .55rem; }}
  .pm-split div {{ min-width: 3px; }}
  .pm-key {{ display: flex; flex-wrap: wrap; gap: .3rem 1.3rem; color: {INK}; font-size: .94rem; font-variant-numeric: tabular-nums; }}
  .pm-key i {{ display: inline-block; width: .7rem; height: .7rem; margin-right: .4rem; }}
  .pm-key em {{ font-style: normal; color: {MUTED}; }}

  @media (max-width: 640px) {{
    .pm-value {{ font-size: 2.4rem; }} .pm-side {{ text-align: left; }}
    .pm-row {{ grid-template-columns: 1fr 1fr; height: auto; padding: .35rem 0; }} .pm-row .n {{ grid-column: 1 / 3; }}
    .pm-row i {{ width: calc(var(--w) * 70%); }} .pm-row.h .n {{ display: none; }}
  }}
</style>
"""


def setup(title: str):
    st.set_page_config(page_title=title, page_icon=":material/donut_small:", layout="wide")
    st.html(CSS)


# --------------------------------------------------------------------------- charts
def chart(fig, height: int, legend: bool = True, key: str | None = None):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", separators=".,",
        font=dict(family=FONT, size=13, color=MUTED), margin=dict(l=4, r=4, t=30 if legend else 8, b=4),
        showlegend=legend, bargap=0.28,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title_text="", font=dict(size=13, color=INK),
                    itemclick="toggle"),
        hoverlabel=dict(bgcolor=PANEL, bordercolor=LINE, font=dict(family=FONT, size=13, color=INK)))
    fig.update_xaxes(title_font_size=13, gridcolor="#242C35", zerolinecolor=LINE, showline=False, ticks="", automargin=True)
    fig.update_yaxes(title_font_size=13, gridcolor="#242C35", zerolinecolor=LINE, showline=False, ticks="", automargin=True)
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config={"displayModeBar": False, "scrollZoom": False})


def short(name: str, n: int = 34) -> str:
    return name if len(name) <= n else name[: n - 1].rstrip() + "…"


# --------------------------------------------------------------------------- text
def eur(x, dec: int = 0) -> str:
    if pd.isna(x):
        return "n/a"
    return f"{'−' if x < 0 else ''}€{abs(x):,.{dec}f}"


def eur_change(x) -> str:
    return ("+" if x >= 0 else "−") + f"€{abs(x):,.0f}"


def pct(x, dec: int = 1, sign: bool = False) -> str:
    if pd.isna(x):
        return "n/a"
    return f"{x:{'+' if sign else ''}.{dec}%}".replace("-", "−")


def num(x, dec: int = 2, sign: bool = True) -> str:
    if pd.isna(x):
        return "n/a"
    x = 0.0 if abs(x) < 0.5 * 10 ** -dec else x  # no "minus zero"
    return f"{x:{'+' if sign else ''}.{dec}f}".replace("-", "−")


def when(t, exact: bool, tz: str) -> str:
    """Time of a price in the reader's time zone. Daily bars have no time, only a day."""
    if pd.isna(t):
        return ""
    if not exact:
        return f"{t:%d %b} close"
    return f"{t.tz_convert(tz):%d %b %H:%M}"


def timezone() -> str:
    return getattr(st.context, "timezone", None) or "Europe/Rome"


# --------------------------------------------------------------------------- sign-in
def signed_in(title: str) -> bool:
    try:
        secret = st.secrets["APP_PASSWORD"]
    except Exception:
        secret = None
    if not secret:
        st.error("No password is set. Add `APP_PASSWORD` to the app's Secrets (Streamlit Cloud: Settings, then "
                 "Secrets), or to `.streamlit/secrets.toml` on your computer.")
        return False
    if st.session_state.get("auth_ok"):
        return True
    _, mid, _ = st.columns([1, 1.1, 1])
    with mid:
        st.title(title)
        with st.form("login", border=False):
            pwd = st.text_input("Password", type="password")
            if st.form_submit_button("Sign in", type="primary", width="stretch"):
                if hmac.compare_digest(str(pwd).encode(), str(secret).encode()):
                    st.session_state.auth_ok = True
                    st.rerun()
                st.error("Wrong password")
    return False
