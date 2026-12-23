# Custom dark-theme CSS, sidebar disclaimer, session helpers, and Plotly charts.

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

CUSTOM_CSS = """
<style>
/* Main dark clinical-grade background and typography */
.stApp {
    background: linear-gradient(180deg, #090f1d 0%, #0d1526 50%, #0b1120 100%);
    color: #e2e8f0;
}

section[data-testid="stSidebar"] {
    background: #0a1020;
    border-right: 1px solid #1e293b;
}

/* Header banner card */
.hero-banner {
    background: linear-gradient(135deg, #0f1d36 0%, #112a42 60%, #0e2438 100%);
    border: 1px solid #1f3a56;
    border-radius: 14px;
    padding: 1.4rem 1.8rem;
    margin-bottom: 1.2rem;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.32);
}

.hero-title {
    font-size: 1.75rem;
    font-weight: 700;
    color: #f8fafc;
    margin: 0 0 0.35rem 0;
    letter-spacing: -0.02em;
}

.hero-subtitle {
    font-size: 0.96rem;
    color: #94a3b8;
    margin: 0;
}

.hero-badge {
    display: inline-block;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    background: rgba(34, 211, 238, 0.14);
    border: 1px solid rgba(34, 211, 238, 0.4);
    color: #67e8f9;
    font-size: 0.75rem;
    font-weight: 600;
    margin-bottom: 0.6rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

/* KPI metric card */
.kpi-card {
    background: #111b2e;
    border: 1px solid #1f2e48;
    border-radius: 12px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.65rem;
}

.kpi-label {
    font-size: 0.78rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.3rem;
}

.kpi-value {
    font-size: 1.6rem;
    font-weight: 700;
    color: #f1f5f9;
    line-height: 1.2;
}

.kpi-note {
    font-size: 0.76rem;
    color: #38bdf8;
    margin-top: 0.25rem;
}

/* Disclaimer box */
.disclaimer-box {
    background: rgba(245, 158, 11, 0.08);
    border-left: 3px solid #f59e0b;
    border-radius: 6px;
    padding: 0.65rem 0.85rem;
    font-size: 0.8rem;
    color: #fcd34d;
    line-height: 1.4;
    margin-top: 0.8rem;
}

/* Section pill header */
.section-card {
    background: #10192b;
    border: 1px solid #1e2d45;
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin-bottom: 1rem;
}

.status-ok {
    color: #34d399;
    font-weight: 600;
}

.status-warn {
    color: #fbbf24;
    font-weight: 600;
}

.status-err {
    color: #f87171;
    font-weight: 600;
}

/* Tighten Streamlit metric styling */
div[data-testid="stMetric"] {
    background: #111b2e;
    border: 1px solid #1f2e48;
    border-radius: 10px;
    padding: 0.75rem 1rem;
}

div[data-testid="stMetricLabel"] {
    color: #94a3b8;
}

div[data-testid="stMetricValue"] {
    color: #f8fafc;
}
</style>
"""

DISCLAIMER_TEXT = (
    "Research & Visualization Only: This standalone software tool performs classical "
    "digital image processing and statistical analysis. It is not a medical device "
    "and must not be used for clinical diagnosis, screening, or treatment decisions."
)

DARK_LAYOUT = {
    "paper_bgcolor": "rgba(17, 27, 46, 0.85)",
    "plot_bgcolor": "rgba(11, 17, 32, 0.90)",
    "font": {"color": "#e2e8f0", "family": "sans-serif"},
    "margin": {"l": 48, "r": 24, "t": 44, "b": 42},
    "xaxis": {"gridcolor": "#1e293b", "zerolinecolor": "#334155"},
    "yaxis": {"gridcolor": "#1e293b", "zerolinecolor": "#334155"},
}


def apply_dark_theme(page_title="Breast Cancer Lesion Analysis"):
    # Inject custom CSS and render standard sidebar branding and non-clinical disclaimer
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown("### LesionScope DIP")
        st.caption("Classical Segmentation & Quantitative Lesion Analysis")
        if "active_image_name" in st.session_state and st.session_state["active_image_name"]:
            st.info(f"Active Scan:\n**{st.session_state['active_image_name']}**")
            if st.session_state.get("active_gt_mask") is not None:
                st.caption("Ground-truth mask: **Loaded**")
            else:
                st.caption("Ground-truth mask: **None**")
        else:
            st.caption("No scan loaded yet. Select one in **Image Acquisition**.")
        st.markdown(f'<div class="disclaimer-box">{DISCLAIMER_TEXT}</div>', unsafe_allow_html=True)


def render_hero_banner(badge, title, subtitle):
    # Render a styled page header banner
    html = (
        f'<div class="hero-banner">'
        f'<div class="hero-badge">{badge}</div>'
        f'<div class="hero-title">{title}</div>'
        f'<div class="hero-subtitle">{subtitle}</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_kpi_card(label, value, note=""):
    # Render a styled KPI card using custom HTML
    note_html = f'<div class="kpi-note">{note}</div>' if note else ""
    html = (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'{note_html}'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def init_session_defaults():
    # Initialize shared Streamlit session_state keys cleanly
    defaults = {
        "active_image_rgb": None,
        "active_image_name": "",
        "active_gt_mask": None,
        "active_class_label": "Unknown",
        "active_slide_id": "",
        "active_channel_mode": "Red Channel",
        "active_denoised_rgb": None,
        "active_denoised_gray": None,
        "active_denoise_method": "None",
        "active_enhanced_gray": None,
        "active_enhance_method": "None",
        "active_raw_mask": None,
        "active_seg_method": "",
        "active_seg_latency_ms": 0.0,
        "active_final_mask": None,
        "active_overlay_rgb": None,
        "active_morph_steps": [],
        "active_features": None,
        "acquired_batch": [],
        "manual_labels": {},
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_plotly_dark(fig, title=""):
    # Apply consistent dark theme styling to a Plotly figure
    fig.update_layout(
        title={"text": title, "font": {"color": "#f1f5f9", "size": 15}},
        paper_bgcolor=DARK_LAYOUT["paper_bgcolor"],
        plot_bgcolor=DARK_LAYOUT["plot_bgcolor"],
        font=DARK_LAYOUT["font"],
        margin=DARK_LAYOUT["margin"],
        xaxis=dict(DARK_LAYOUT["xaxis"]),
        yaxis=dict(DARK_LAYOUT["yaxis"]),
    )
    return fig


def make_bar_chart(df, x_col, y_col, title, color_col=None, color_discrete_sequence=None):
    # Create a clean dark-themed Plotly bar chart
    if color_discrete_sequence is None:
        color_discrete_sequence = ["#22d3ee", "#34d399", "#fbbf24", "#f87171", "#a78bfa", "#fb7185"]
    fig = px.bar(
        df,
        x=x_col,
        y=y_col,
        color=color_col,
        text_auto=True,
        color_discrete_sequence=color_discrete_sequence,
    )
    fig.update_traces(textposition="outside")
    return apply_plotly_dark(fig, title)


def make_histogram_figure(image_array, title="Intensity Histogram"):
    # Create grayscale or RGB intensity histogram figure
    fig = go.Figure()
    if image_array.ndim == 2:
        hist, _ = np.histogram(image_array.flatten(), bins=256, range=(0, 256))
        bins = list(range(256))
        fig.add_trace(
            go.Scatter(
                x=bins,
                y=hist,
                mode="lines",
                fill="tozeroy",
                name="Intensity",
                line=dict(color="#22d3ee", width=1.8),
            )
        )
    else:
        channels = [
            ("Red", 0, "#f87171"),
            ("Green", 1, "#34d399"),
            ("Blue", 2, "#60a5fa"),
        ]
        bins = list(range(256))
        for name, idx, color in channels:
            hist, _ = np.histogram(image_array[:, :, idx].flatten(), bins=256, range=(0, 256))
            fig.add_trace(
                go.Scatter(
                    x=bins,
                    y=hist,
                    mode="lines",
                    name=name,
                    line=dict(color=color, width=1.6),
                )
            )
    fig.update_layout(xaxis_title="Pixel Intensity (0-255)", yaxis_title="Pixel Count")
    return apply_plotly_dark(fig, title)


def make_confusion_matrix_figure(cm, labels, title="Confusion Matrix"):
    # Create a readable dark-themed confusion matrix heatmap
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            text=cm,
            texttemplate="%{text}",
            textfont={"size": 15, "color": "#f8fafc"},
            colorscale=[[0.0, "#0f172a"], [0.5, "#0e7490"], [1.0, "#22d3ee"]],
            showscale=True,
        )
    )
    fig.update_layout(
        xaxis_title="Predicted Label",
        yaxis_title="True Label",
        yaxis_autorange="reversed",
    )
    return apply_plotly_dark(fig, title)
