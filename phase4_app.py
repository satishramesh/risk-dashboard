import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Risk & Compliance Dashboard", page_icon="📊", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.main-header { font-size: 2rem; font-weight: 700; color: #CADCFC; margin-bottom: 0.2rem; }
.sub-header { font-size: 0.95rem; color: #9CA3AF; margin-bottom: 1.5rem; }
.section-title { font-size: 1.1rem; font-weight: 600; color: #CADCFC; border-bottom: 2px solid #2A3A80; padding-bottom: 0.3rem; margin-bottom: 1rem; }
div[data-testid="stMetric"] { background: #1E2761 !important; border-radius: 10px; padding: 0.8rem 1rem; }
div[data-testid="stMetric"] label { color: #CADCFC !important; font-weight: 600; }
div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #F59E0B !important; font-size: 1.6rem !important; font-weight: 700 !important; }
div[data-testid="stMetric"] [data-testid="stMetricDelta"] { color: #CADCFC !important; }
</style>
""", unsafe_allow_html=True)

# ── SIDEBAR ────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Dashboard Controls")
    st.markdown("---")
    all_tickers = ["NVDA", "JPM", "LLY", "TSLA", "NEE", "AAPL", "GS", "BAC", "AMZN", "MS"]
    selected_tickers = st.multiselect("Select Stocks (2–10)", options=all_tickers,
                                       default=["NVDA", "JPM", "LLY", "TSLA", "NEE", "GS", "BAC"])
    st.markdown("---")
    st.markdown("**Date Range**")
    col1, col2 = st.columns(2)
    with col1:
        start = st.date_input("From", value=(datetime.today() - timedelta(days=3*365)).date())
    with col2:
        end = st.date_input("To", value=datetime.today().date())
    st.markdown("---")
    var_conf = st.selectbox("VaR Confidence Level", options=[0.95, 0.99],
                             format_func=lambda x: f"{int(x*100)}%")
    rolling_window = st.slider("Rolling Volatility Window (days)", 10, 60, 30, 5)
    st.markdown("---")
    st.caption("Data: Simulated based on real historical characteristics")

if len(selected_tickers) < 2:
    st.warning("Please select at least 2 stocks from the sidebar.")
    st.stop()

# ── GENERATE DATA ──────────────────────────────────────────
@st.cache_data
def generate_data(tickers, start, end):
    np.random.seed(42)
    dates = pd.bdate_range(str(start), str(end))
    n = len(dates)
    if n < 30:
        return None, None
    params = {
        "NVDA": {"drift": 0.0015, "vol": 0.038, "start": 15},
        "JPM":  {"drift": 0.0005, "vol": 0.016, "start": 165},
        "LLY":  {"drift": 0.0012, "vol": 0.018, "start": 270},
        "TSLA": {"drift": 0.0002, "vol": 0.045, "start": 120},
        "NEE":  {"drift":-0.0002, "vol": 0.015, "start": 85},
        "AAPL": {"drift": 0.0006, "vol": 0.018, "start": 175},
        "GS":   {"drift": 0.0005, "vol": 0.019, "start": 350},
        "BAC":  {"drift": 0.0004, "vol": 0.020, "start": 35},
        "AMZN": {"drift": 0.0007, "vol": 0.022, "start": 100},
        "MS":   {"drift": 0.0004, "vol": 0.019, "start": 88},
    }
    prices_dict = {}
    for t in tickers:
        p = params.get(t, {"drift": 0.0004, "vol": 0.020, "start": 100})
        price = [p["start"]]
        for _ in range(n - 1):
            price.append(price[-1] * (1 + p["drift"] + p["vol"] * np.random.randn()))
        prices_dict[t] = price
    prices  = pd.DataFrame(prices_dict, index=dates)
    returns = prices.pct_change().dropna()
    return prices, returns

prices, returns = generate_data(tuple(selected_tickers), start, end)

if prices is None:
    st.error("Date range too short. Please select at least 30 trading days.")
    st.stop()

tickers = [t for t in selected_tickers if t in prices.columns]

# ── METRICS ────────────────────────────────────────────────
def compute_var(r, c):
    return np.percentile(r.dropna(), (1-c)*100)

def compute_mdd(p):
    return ((p - p.cummax()) / p.cummax()).min()

def compute_sharpe(r, rf=0.04):
    return (r.mean()*252 - rf) / (r.std()*np.sqrt(252)) if r.std() > 0 else 0

def compute_beta(r, mkt):
    aligned = pd.concat([r, mkt], axis=1).dropna()
    if len(aligned) < 10:
        return np.nan
    cov = np.cov(aligned.iloc[:,0], aligned.iloc[:,1])
    return cov[0,1] / cov[1,1]

np.random.seed(99)
n = len(returns)
sp500 = pd.Series(0.0003 + 0.012*np.random.randn(n), index=returns.index)

rows = []
for t in tickers:
    r = returns[t].dropna()
    p = prices[t].dropna()
    rows.append({
        "Ticker": t,
        "Total Return (%)":  (p.iloc[-1]/p.iloc[0]-1)*100,
        "Ann. Vol (%)":      r.std()*np.sqrt(252)*100,
        "Sharpe Ratio":      compute_sharpe(r),
        "Max Drawdown (%)":  compute_mdd(p)*100,
        f"VaR {int(var_conf*100)}% (%)": compute_var(r, var_conf)*100,
        "Beta":              compute_beta(r, sp500),
    })

mdf = pd.DataFrame(rows).set_index("Ticker")
rolling_vol = returns[tickers].rolling(rolling_window).std() * np.sqrt(252) * 100
avg_vol = mdf["Ann. Vol (%)"].mean()
var_key = f"VaR {int(var_conf*100)}% (%)"

def get_flags(row):
    flags = []
    if row["Ann. Vol (%)"] > avg_vol * 1.8:      flags.append("🔴 High Volatility")
    if row["Max Drawdown (%)"] < -40:             flags.append("🔴 Severe Drawdown")
    if row[var_key] < -4:                         flags.append("🟡 Elevated VaR")
    if row["Beta"] > 1.8:                         flags.append("🟡 High Market Sensitivity")
    if not flags:                                  flags.append("🟢 No Issues")
    return " | ".join(flags)

mdf["Risk Flags"] = mdf.apply(get_flags, axis=1)

# ── HEADER ─────────────────────────────────────────────────
st.markdown("<div class='main-header'>📊 Risk & Compliance Analytics Dashboard</div>", unsafe_allow_html=True)
st.markdown(f"<div class='sub-header'>Portfolio: {', '.join(tickers)}  |  {start} → {end}</div>", unsafe_allow_html=True)

# ── KPI ROW ────────────────────────────────────────────────
st.markdown("<div class='section-title'>Portfolio Snapshot</div>", unsafe_allow_html=True)
kpi_cols = st.columns(min(len(tickers), 7))
for i, t in enumerate(tickers[:7]):
    with kpi_cols[i]:
        st.metric(label=f"**{t}**",
                  value=f"{mdf.loc[t, 'Total Return (%)']:+.1f}%",
                  delta=f"Vol: {mdf.loc[t, 'Ann. Vol (%)']:.1f}%",
                  delta_color="off")

st.markdown("---")

# ── PRICE + VOLATILITY ─────────────────────────────────────
c1, c2 = st.columns([3, 2])
with c1:
    st.markdown("<div class='section-title'>📈 Normalized Price Performance (Base = 100)</div>", unsafe_allow_html=True)
    norm = (prices[tickers] / prices[tickers].iloc[0]) * 100
    fig = go.Figure()
    for t in tickers:
        fig.add_trace(go.Scatter(x=norm.index, y=norm[t], name=t, mode="lines", line=dict(width=2)))
    fig.add_hline(y=100, line_dash="dot", line_color="gray", opacity=0.5)
    fig.update_layout(height=300, margin=dict(l=0,r=0,t=10,b=0),
                      plot_bgcolor="#111827", paper_bgcolor="#111827",
                      yaxis=dict(gridcolor="#1F2937", color="#9CA3AF"),
                      xaxis=dict(gridcolor="#1F2937", color="#9CA3AF"),
                      legend=dict(orientation="h", y=1.05, font=dict(color="#9CA3AF")))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("All stocks rebased to 100 at start date.")

with c2:
    st.markdown(f"<div class='section-title'>🌊 Rolling {rolling_window}-Day Volatility (%)</div>", unsafe_allow_html=True)
    fig2 = go.Figure()
    for t in tickers:
        fig2.add_trace(go.Scatter(x=rolling_vol.index, y=rolling_vol[t], name=t, mode="lines", line=dict(width=1.8)))
    fig2.update_layout(height=300, margin=dict(l=0,r=0,t=10,b=0),
                       plot_bgcolor="#111827", paper_bgcolor="#111827",
                       yaxis=dict(gridcolor="#1F2937", color="#9CA3AF"),
                       xaxis=dict(gridcolor="#1F2937", color="#9CA3AF"),
                       legend=dict(orientation="h", y=1.05, font=dict(color="#9CA3AF")))
    st.plotly_chart(fig2, use_container_width=True)
    st.caption(f"Computed on {rolling_window}-day rolling window, annualized.")

st.markdown("---")

# ── DRAWDOWN + CORRELATION ─────────────────────────────────
c3, c4 = st.columns([3, 2])
with c3:
    st.markdown("<div class='section-title'>📉 Drawdown from Peak (%)</div>", unsafe_allow_html=True)
    fig3 = go.Figure()
    for t in tickers:
        p = prices[t].dropna()
        dd = (p - p.cummax()) / p.cummax() * 100
        fig3.add_trace(go.Scatter(x=dd.index, y=dd.values, name=t, mode="lines", line=dict(width=1.8)))
    fig3.add_hline(y=-20, line_dash="dash", line_color="#F59E0B",
                   annotation_text="-20% Warning", annotation_position="right")
    fig3.add_hline(y=-40, line_dash="dash", line_color="#EF4444",
                   annotation_text="-40% Danger", annotation_position="right")
    fig3.update_layout(height=300, margin=dict(l=0,r=0,t=10,b=0),
                       plot_bgcolor="#111827", paper_bgcolor="#111827",
                       yaxis=dict(gridcolor="#1F2937", color="#9CA3AF"),
                       xaxis=dict(gridcolor="#1F2937", color="#9CA3AF"),
                       legend=dict(orientation="h", y=1.05, font=dict(color="#9CA3AF")))
    st.plotly_chart(fig3, use_container_width=True)
    st.caption("Breaching -40% triggers a compliance flag.")

with c4:
    st.markdown("<div class='section-title'>🔗 Return Correlation Matrix</div>", unsafe_allow_html=True)
    corr = returns[tickers].corr()
    fig4 = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdYlGn", zmin=-1, zmax=1, aspect="auto")
    fig4.update_layout(height=300, margin=dict(l=0,r=0,t=10,b=0),
                       coloraxis_showscale=False, paper_bgcolor="#111827",
                       font=dict(color="#9CA3AF"))
    fig4.update_traces(textfont_size=11)
    st.plotly_chart(fig4, use_container_width=True)
    st.caption("Green = low correlation (good diversification).")

st.markdown("---")

# ── VaR + BETA ─────────────────────────────────────────────
c5, c6 = st.columns(2)
with c5:
    st.markdown(f"<div class='section-title'>⚠️ Value at Risk (VaR) — {int(var_conf*100)}% Confidence</div>", unsafe_allow_html=True)
    vv  = [mdf.loc[t, var_key] for t in tickers]
    bc  = ["#EF4444" if v < -4 else "#F59E0B" if v < -2.5 else "#10B981" for v in vv]
    fig5 = go.Figure(go.Bar(x=tickers, y=vv, marker_color=bc,
                            text=[f"{v:.2f}%" for v in vv], textposition="outside",
                            textfont=dict(color="#F9FAFB")))
    fig5.add_hline(y=-4, line_dash="dash", line_color="#EF4444",
                   annotation_text="High Risk (-4%)", annotation_position="right",
                   annotation_font_color="#EF4444")
    fig5.update_layout(height=300, margin=dict(l=0,r=0,t=10,b=0),
                       plot_bgcolor="#111827", paper_bgcolor="#111827",
                       yaxis=dict(gridcolor="#1F2937", color="#9CA3AF"),
                       xaxis=dict(color="#9CA3AF"), showlegend=False)
    st.plotly_chart(fig5, use_container_width=True)
    st.caption(f"Worst expected daily loss at {int(var_conf*100)}% confidence.")

with c6:
    st.markdown("<div class='section-title'>📡 Beta — Market Sensitivity (vs. S&P 500)</div>", unsafe_allow_html=True)
    bv  = [mdf.loc[t, "Beta"] for t in tickers]
    bc2 = ["#EF4444" if b > 1.8 else "#F59E0B" if b > 1.2 else "#10B981" for b in bv]
    fig6 = go.Figure(go.Bar(x=tickers, y=bv, marker_color=bc2,
                            text=[f"{b:.2f}" for b in bv], textposition="outside",
                            textfont=dict(color="#F9FAFB")))
    fig6.add_hline(y=1.0, line_dash="dot", line_color="#9CA3AF",
                   annotation_text="Market = 1.0", annotation_position="right",
                   annotation_font_color="#9CA3AF")
    fig6.add_hline(y=1.8, line_dash="dash", line_color="#EF4444",
                   annotation_text="High Risk", annotation_position="right",
                   annotation_font_color="#EF4444")
    fig6.update_layout(height=300, margin=dict(l=0,r=0,t=10,b=0),
                       plot_bgcolor="#111827", paper_bgcolor="#111827",
                       yaxis=dict(gridcolor="#1F2937", color="#9CA3AF"),
                       xaxis=dict(color="#9CA3AF"), showlegend=False)
    st.plotly_chart(fig6, use_container_width=True)
    st.caption("Beta > 1.8 triggers a compliance flag.")

st.markdown("---")

# ── METRICS TABLE ──────────────────────────────────────────
st.markdown("<div class='section-title'>📋 Full Risk Metrics Table</div>", unsafe_allow_html=True)
disp = mdf.copy()
disp["Total Return (%)"]  = disp["Total Return (%)"].map("{:+.1f}%".format)
disp["Ann. Vol (%)"]      = disp["Ann. Vol (%)"].map("{:.1f}%".format)
disp["Sharpe Ratio"]      = disp["Sharpe Ratio"].map("{:.2f}".format)
disp["Max Drawdown (%)"]  = disp["Max Drawdown (%)"].map("{:.1f}%".format)
disp[var_key]             = disp[var_key].map("{:.2f}%".format)
disp["Beta"]              = disp["Beta"].map("{:.2f}".format)
st.dataframe(disp, use_container_width=True, height=280)

st.markdown("---")

# ── FLAG PANEL ─────────────────────────────────────────────
st.markdown("<div class='section-title'>🚨 Regulatory Flag Panel</div>", unsafe_allow_html=True)
flag_cols = st.columns(len(tickers))
for i, t in enumerate(tickers):
    with flag_cols[i]:
        flag = mdf.loc[t, "Risk Flags"]
        vol  = mdf.loc[t, "Ann. Vol (%)"]
        mdd  = mdf.loc[t, "Max Drawdown (%)"]
        var  = mdf.loc[t, var_key]
        beta = mdf.loc[t, "Beta"]
        border = "#EF4444" if "🔴" in flag else "#F59E0B" if "🟡" in flag else "#10B981"
        bg     = "#2D1515" if "🔴" in flag else "#2D2010" if "🟡" in flag else "#0F2D1A"
        st.markdown(f"""
        <div style="background:{bg};border:2px solid {border};border-radius:10px;
                    padding:0.8rem;text-align:center;min-height:160px;">
            <div style="font-size:1.1rem;font-weight:700;color:#F9FAFB;">{t}</div>
            <div style="font-size:0.8rem;color:#D1D5DB;margin-top:0.4rem;">
                Vol: {vol:.1f}%<br>MDD: {mdd:.1f}%<br>VaR: {var:.2f}%<br>Beta: {beta:.2f}
            </div>
            <div style="font-size:0.78rem;margin-top:0.5rem;color:#F9FAFB;">{flag.replace(" | ","<br>")}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("---")

# ── GLOSSARY ───────────────────────────────────────────────
with st.expander("📖 Metric Glossary"):
    st.markdown("""
| Metric | Definition | Why It Matters |
|--------|-----------|----------------|
| **Total Return** | % gain or loss over the selected period | Raw performance measure |
| **Annualized Volatility** | Std dev of daily returns × √252 | Day-to-day price risk |
| **Sharpe Ratio** | (Return − Risk-Free Rate) / Volatility | Risk-adjusted return |
| **Max Drawdown** | Largest peak-to-trough decline | Worst loss experienced |
| **Value at Risk** | Worst expected daily loss at confidence level | Regulatory risk standard |
| **Beta** | Sensitivity to S&P 500 moves | Market amplification |
| **Correlation** | How stocks move together (−1 to +1) | Diversification quality |

**Flags:** 🔴 High Volatility / Severe Drawdown | 🟡 Elevated VaR / High Beta | 🟢 No Issues
""")
