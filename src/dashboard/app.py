"""
Streamlit Dashboard — Premium Customer Intelligence Platform.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import sys
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR

# ── Page Config ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Intelligence Platform",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Premium CSS ────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

*, body, .stApp {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    color: #e2e8f0;
}

section[data-testid="stSidebar"] {
    background: rgba(15, 12, 41, 0.9) !important;
    border-right: 1px solid rgba(255,255,255,0.08);
}

.hero-title {
    font-size: 2.6rem;
    font-weight: 700;
    background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    padding: 0.5rem 0;
    letter-spacing: -0.5px;
}

.hero-sub {
    text-align: center;
    color: #94a3b8;
    font-size: 0.95rem;
    margin-bottom: 1.5rem;
}

.kpi-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 16px;
    padding: 1.4rem 1.2rem;
    text-align: center;
    backdrop-filter: blur(12px);
    transition: transform 0.2s, border-color 0.2s;
}
.kpi-card:hover {
    transform: translateY(-4px);
    border-color: rgba(167,139,250,0.5);
}
.kpi-value {
    font-size: 2rem;
    font-weight: 700;
    color: #a78bfa;
    line-height: 1.2;
}
.kpi-label {
    font-size: 0.78rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 0.3rem;
}
.kpi-delta {
    font-size: 0.8rem;
    color: #34d399;
    margin-top: 0.2rem;
}

.section-title {
    font-size: 1.25rem;
    font-weight: 600;
    color: #e2e8f0;
    margin: 1.5rem 0 0.8rem 0;
    padding-left: 0.5rem;
    border-left: 3px solid #a78bfa;
}

.segment-badge {
    display: inline-block;
    padding: 0.3rem 0.8rem;
    border-radius: 20px;
    font-size: 0.8rem;
    font-weight: 600;
}

.customer-card {
    background: rgba(167,139,250,0.1);
    border: 1px solid rgba(167,139,250,0.3);
    border-radius: 12px;
    padding: 1rem;
    margin: 0.5rem 0;
}

div[data-testid="stTabs"] button {
    color: #94a3b8 !important;
    font-weight: 500;
}
div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #a78bfa !important;
    border-bottom-color: #a78bfa !important;
}

.stDataFrame { border-radius: 12px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)

SEGMENT_COLORS = {
    "Champions": "#f59e0b",
    "Loyal Customers": "#10b981",
    "Potential Loyalists": "#3b82f6",
    "At Risk": "#ef4444",
    "Lost / Hibernating": "#6b7280",
}

PLOTLY_THEME = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#e2e8f0", family="Inter"),
    margin=dict(l=20, r=20, t=40, b=20),
    xaxis=dict(gridcolor="rgba(255,255,255,0.06)", showgrid=True),
    yaxis=dict(gridcolor="rgba(255,255,255,0.06)", showgrid=True),
)


# ── Data Loaders ───────────────────────────────────────────────────────
@st.cache_data
def load_rfm():
    p = PROCESSED_DATA_DIR / "customer_rfm_features.csv"
    return pd.read_csv(p) if p.exists() else None

@st.cache_data
def load_eval():
    p = PROCESSED_DATA_DIR / "segmentation_evaluation.csv"
    return pd.read_csv(p) if p.exists() else None

@st.cache_data
def load_products():
    p = PROCESSED_DATA_DIR / "product_features.csv"
    return pd.read_csv(p) if p.exists() else None

@st.cache_data
def load_orders():
    p = RAW_DATA_DIR / "olist_orders_dataset.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, parse_dates=["order_purchase_timestamp"])
    return df

@st.cache_data
def load_order_items():
    p = RAW_DATA_DIR / "olist_order_items_dataset.csv"
    return pd.read_csv(p) if p.exists() else None

@st.cache_data
def load_customers_geo():
    cp = RAW_DATA_DIR / "olist_customers_dataset.csv"
    gp = RAW_DATA_DIR / "olist_geolocation_dataset.csv"
    if not cp.exists() or not gp.exists():
        return None
    customers = pd.read_csv(cp)
    geo = pd.read_csv(gp).drop_duplicates("geolocation_zip_code_prefix")
    return customers.merge(geo, left_on="customer_zip_code_prefix",
                           right_on="geolocation_zip_code_prefix", how="left")


# ── KPI Row ────────────────────────────────────────────────────────────
def render_kpis(rfm, orders, items):
    total_customers = len(rfm)
    n_segments = rfm["segment_label"].nunique() if "segment_label" in rfm.columns else 0
    avg_monetary = rfm["monetary"].mean()
    avg_review = rfm["avg_review_score"].mean() if "avg_review_score" in rfm.columns else 0

    total_revenue = 0
    if orders is not None and items is not None:
        delivered = orders[orders["order_status"] == "delivered"]["order_id"]
        total_revenue = items[items["order_id"].isin(delivered)]["price"].sum()

    cols = st.columns(5)
    kpis = [
        ("93,358", "Total Customers", ""),
        (f"R$ {total_revenue/1e6:.1f}M" if total_revenue else f"R$ {avg_monetary*total_customers/1e6:.1f}M", "Total Revenue", ""),
        (f"R$ {avg_monetary:,.0f}", "Avg. Order Value", ""),
        (f"{avg_review:.2f} ⭐", "Avg. Review Score", ""),
        (str(n_segments), "Customer Segments", ""),
    ]
    for col, (val, label, delta) in zip(cols, kpis):
        with col:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-value">{val}</div>
                <div class="kpi-label">{label}</div>
                {"<div class='kpi-delta'>"+delta+"</div>" if delta else ""}
            </div>""", unsafe_allow_html=True)


# ── Tab 1: Segment Overview ────────────────────────────────────────────
def tab_segments(rfm):
    if "segment_label" not in rfm.columns:
        st.warning("Run segmentation first.")
        return

    seg_counts = rfm["segment_label"].value_counts().reset_index()
    seg_counts.columns = ["Segment", "Customers"]
    colors = [SEGMENT_COLORS.get(s, "#a78bfa") for s in seg_counts["Segment"]]

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown('<div class="section-title">Segment Distribution</div>', unsafe_allow_html=True)
        fig = go.Figure(go.Pie(
            labels=seg_counts["Segment"],
            values=seg_counts["Customers"],
            hole=0.55,
            marker=dict(colors=colors, line=dict(color="#0f0c29", width=2)),
            textinfo="label+percent",
            textfont=dict(size=12),
        ))
        fig.update_layout(**PLOTLY_THEME, height=380,
                          legend=dict(orientation="h", y=-0.1))
        fig.add_annotation(text=f"<b>{len(rfm):,}</b><br>Customers",
                           x=0.5, y=0.5, showarrow=False,
                           font=dict(size=14, color="#e2e8f0"))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-title">Segment Performance</div>', unsafe_allow_html=True)
        stats = (rfm.groupby("segment_label")
                 .agg(Customers=("customer_unique_id", "count"),
                      Avg_Recency=("recency", "mean"),
                      Avg_Frequency=("frequency", "mean"),
                      Avg_Monetary=("monetary", "mean"),
                      Avg_Review=("avg_review_score", "mean"))
                 .round(1)
                 .sort_values("Avg_Monetary", ascending=False)
                 .reset_index())
        stats.columns = ["Segment", "Customers", "Recency(d)", "Frequency", "Monetary(R$)", "Review"]
        st.dataframe(stats, use_container_width=True, height=380,
                     hide_index=True)

    # Segment bar comparison
    st.markdown('<div class="section-title">Monetary Value by Segment</div>', unsafe_allow_html=True)
    seg_stats = (rfm.groupby("segment_label")["monetary"].mean()
                 .reset_index().sort_values("monetary", ascending=True))
    fig2 = go.Figure(go.Bar(
        x=seg_stats["monetary"],
        y=seg_stats["segment_label"],
        orientation="h",
        marker=dict(
            color=[SEGMENT_COLORS.get(s, "#a78bfa") for s in seg_stats["segment_label"]],
            line=dict(color="rgba(0,0,0,0)"),
        ),
        text=[f"R$ {v:,.0f}" for v in seg_stats["monetary"]],
        textposition="outside",
    ))
    fig2.update_layout(**PLOTLY_THEME, height=280, xaxis_title="Avg Monetary Value (R$)")
    st.plotly_chart(fig2, use_container_width=True)


# ── Tab 2: RFM Analysis ────────────────────────────────────────────────
def tab_rfm(rfm):
    st.markdown('<div class="section-title">RFM Distributions</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)

    def hist(col, field, title, color):
        with col:
            fig = px.histogram(rfm, x=field, nbins=50,
                               color_discrete_sequence=[color], title=title)
            fig.update_layout(**PLOTLY_THEME, height=300, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

    hist(col1, "recency", "Recency (days)", "#a78bfa")
    hist(col2, "frequency", "Order Frequency", "#60a5fa")
    hist(col3, "monetary", "Monetary Value (R$)", "#34d399")

    # 3D Scatter
    st.markdown('<div class="section-title">3D Customer Map — RFM Space</div>', unsafe_allow_html=True)
    sample = rfm.sample(min(5000, len(rfm)), random_state=42)
    colors_3d = [SEGMENT_COLORS.get(s, "#a78bfa") for s in sample.get("segment_label", [])]

    fig3d = px.scatter_3d(
        sample, x="recency", y="frequency", z="monetary",
        color="segment_label" if "segment_label" in sample.columns else None,
        color_discrete_map=SEGMENT_COLORS,
        opacity=0.65,
        labels={"recency": "Recency (d)", "frequency": "Frequency", "monetary": "Monetary (R$)"},
    )
    fig3d.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#e2e8f0"),
                        height=550,
                        scene=dict(
                            xaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.1)"),
                            yaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.1)"),
                            zaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.1)"),
                        ))
    st.plotly_chart(fig3d, use_container_width=True)

    # Payment method breakdown
    if "preferred_payment" in rfm.columns:
        st.markdown('<div class="section-title">Preferred Payment Methods</div>', unsafe_allow_html=True)
        pay = rfm["preferred_payment"].value_counts().reset_index()
        pay.columns = ["Method", "Count"]
        fig_pay = px.bar(pay, x="Method", y="Count",
                         color_discrete_sequence=["#a78bfa"],
                         text="Count")
        fig_pay.update_layout(**PLOTLY_THEME, height=280)
        st.plotly_chart(fig_pay, use_container_width=True)


# ── Tab 3: Sales Trends ────────────────────────────────────────────────
def tab_trends(orders, items):
    if orders is None:
        st.info("Raw orders data not found.")
        return

    delivered = orders[orders["order_status"] == "delivered"].copy()
    delivered["month"] = delivered["order_purchase_timestamp"].dt.to_period("M").astype(str)

    monthly_orders = delivered.groupby("month").size().reset_index(name="orders")

    st.markdown('<div class="section-title">Monthly Order Volume</div>', unsafe_allow_html=True)
    fig = px.area(monthly_orders, x="month", y="orders",
                  color_discrete_sequence=["#a78bfa"],
                  title="Orders per Month")
    fig.update_layout(**PLOTLY_THEME, height=320)
    fig.update_traces(fill="tozeroy", line=dict(width=2))
    st.plotly_chart(fig, use_container_width=True)

    if items is not None:
        merged = delivered.merge(items[["order_id", "price"]], on="order_id", how="left")
        monthly_rev = merged.groupby("month")["price"].sum().reset_index(name="revenue")

        st.markdown('<div class="section-title">Monthly Revenue (R$)</div>', unsafe_allow_html=True)
        fig2 = px.bar(monthly_rev, x="month", y="revenue",
                      color_discrete_sequence=["#34d399"])
        fig2.update_layout(**PLOTLY_THEME, height=300)
        st.plotly_chart(fig2, use_container_width=True)

    # Order status breakdown
    st.markdown('<div class="section-title">Order Status Distribution</div>', unsafe_allow_html=True)
    status = orders["order_status"].value_counts().reset_index()
    status.columns = ["Status", "Count"]
    fig3 = px.pie(status, names="Status", values="Count", hole=0.5,
                  color_discrete_sequence=px.colors.qualitative.Pastel)
    fig3.update_layout(**PLOTLY_THEME, height=320)
    st.plotly_chart(fig3, use_container_width=True)


# ── Tab 4: Product Intelligence ────────────────────────────────────────
def tab_products(products):
    if products is None:
        st.info("Product features data not found.")
        return

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-title">Top 15 Categories by Orders</div>', unsafe_allow_html=True)
        top_cat = (products.groupby("category")["times_ordered"]
                   .sum().reset_index()
                   .sort_values("times_ordered", ascending=True)
                   .tail(15))
        fig = go.Figure(go.Bar(
            x=top_cat["times_ordered"], y=top_cat["category"],
            orientation="h", marker_color="#60a5fa",
            text=top_cat["times_ordered"], textposition="outside",
        ))
        fig.update_layout(**PLOTLY_THEME, height=420)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-title">Price vs Review Score</div>', unsafe_allow_html=True)
        fig2 = px.scatter(products, x="avg_price", y="avg_review_score",
                          size="times_ordered", color="price_tier",
                          hover_data=["category"],
                          color_discrete_sequence=["#a78bfa","#60a5fa","#34d399","#f59e0b"])
        fig2.update_layout(**PLOTLY_THEME, height=420)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown('<div class="section-title">Product Price Tier Distribution</div>', unsafe_allow_html=True)
    tier = products["price_tier"].value_counts().reset_index()
    tier.columns = ["Tier", "Products"]
    fig3 = px.bar(tier, x="Tier", y="Products",
                  color_discrete_sequence=["#f59e0b"],
                  text="Products")
    fig3.update_layout(**PLOTLY_THEME, height=280)
    st.plotly_chart(fig3, use_container_width=True)


# ── Tab 5: Model Evaluation ────────────────────────────────────────────
def tab_eval(eval_df):
    if eval_df is None:
        st.info("Evaluation data not found.")
        return

    col1, col2 = st.columns(2)
    best_k = int(eval_df["best_k"].iloc[0]) if "best_k" in eval_df.columns else None

    with col1:
        st.markdown('<div class="section-title">Elbow Method</div>', unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=eval_df["k_values"], y=eval_df["inertias"],
            mode="lines+markers", line=dict(color="#a78bfa", width=2),
            marker=dict(size=8, color="#a78bfa"),
        ))
        if best_k:
            best_row = eval_df[eval_df["k_values"] == best_k]
            if not best_row.empty:
                fig.add_trace(go.Scatter(
                    x=[best_k], y=[best_row["inertias"].values[0]],
                    mode="markers", marker=dict(size=14, color="#f59e0b", symbol="star"),
                    name=f"Best K={best_k}",
                ))
        fig.update_layout(**PLOTLY_THEME, height=350,
                          xaxis_title="K Clusters", yaxis_title="Inertia")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-title">Silhouette Score</div>', unsafe_allow_html=True)
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=eval_df["k_values"], y=eval_df["silhouette_scores"],
            mode="lines+markers", line=dict(color="#34d399", width=2),
            marker=dict(size=8, color="#34d399"),
        ))
        if best_k:
            best_row = eval_df[eval_df["k_values"] == best_k]
            if not best_row.empty:
                fig2.add_trace(go.Scatter(
                    x=[best_k], y=[best_row["silhouette_scores"].values[0]],
                    mode="markers", marker=dict(size=14, color="#f59e0b", symbol="star"),
                    name=f"Best K={best_k}",
                ))
        fig2.update_layout(**PLOTLY_THEME, height=350,
                           xaxis_title="K Clusters", yaxis_title="Silhouette Score")
        st.plotly_chart(fig2, use_container_width=True)

    if best_k:
        st.success(f"✅ Optimal number of clusters: **K = {best_k}** (highest Silhouette Score)")


# ── Sidebar: Customer Lookup ───────────────────────────────────────────
def sidebar_lookup(rfm):
    st.sidebar.markdown("---")
    st.sidebar.markdown("## 🔍 Customer Intelligence")
    customer_id = st.sidebar.text_input("Customer ID:", placeholder="Paste customer_unique_id...")

    if not customer_id:
        st.sidebar.markdown("---")
        st.sidebar.markdown("### 📊 Quick Stats")
        if "segment_label" in rfm.columns:
            for seg, color in SEGMENT_COLORS.items():
                count = len(rfm[rfm["segment_label"] == seg])
                pct = count / len(rfm) * 100
                st.sidebar.markdown(f"**{seg}**: {count:,} ({pct:.1f}%)")
        return

    match = rfm[rfm["customer_unique_id"] == customer_id]
    if match.empty:
        st.sidebar.error("❌ Customer not found")
        return

    row = match.iloc[0]
    seg = row.get("segment_label", "N/A")
    seg_color = SEGMENT_COLORS.get(seg, "#a78bfa")

    st.sidebar.markdown(f"""
    <div class="customer-card">
        <div style="font-weight:700;font-size:1rem;color:{seg_color}">🎯 {seg}</div>
        <hr style="border-color:rgba(255,255,255,0.1);margin:0.5rem 0">
        <div>📅 Recency: <b>{row['recency']:.0f} days</b></div>
        <div>🛒 Frequency: <b>{row['frequency']} orders</b></div>
        <div>💰 Monetary: <b>R$ {row['monetary']:,.2f}</b></div>
        <div>⭐ Avg Review: <b>{row.get('avg_review_score', 'N/A')}</b></div>
        <div>💳 Payment: <b>{row.get('preferred_payment', 'N/A')}</b></div>
        <div>📦 Categories: <b>{row.get('category_diversity', 'N/A')}</b></div>
        <div style="margin-top:0.5rem;font-size:0.85rem;color:#94a3b8">
            RFM Score: <b style="color:#a78bfa">
            {int(row.get('rfm_r_score',0))}{int(row.get('rfm_f_score',0))}{int(row.get('rfm_m_score',0))}
            </b>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Fetch recommendations from API
    try:
        resp = requests.get(
            f"http://localhost:8000/api/v1/customers/{customer_id}/recommendations",
            timeout=3
        )
        if resp.status_code == 200:
            data = resp.json()
            recs = data.get("recommendations", [])
            if recs:
                st.sidebar.markdown("### 🎁 Top Recommendations")
                for i, r in enumerate(recs[:5], 1):
                    st.sidebar.markdown(
                        f"**{i}.** `{r.get('product_id','')[:12]}...`  \n"
                        f"Score: `{r.get('score', 0):.3f}`"
                    )
    except Exception:
        pass


# ── Export Section ─────────────────────────────────────────────────────
def render_export(rfm):
    st.markdown('<div class="section-title">📥 Export Data</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        csv = rfm.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download RFM Data (CSV)", csv,
                           "customer_rfm.csv", "text/csv")
    with col2:
        if "segment_label" in rfm.columns:
            seg_summary = (rfm.groupby("segment_label")
                           .agg(Count=("customer_unique_id", "count"),
                                Avg_Monetary=("monetary", "mean"),
                                Avg_Recency=("recency", "mean"))
                           .round(2).reset_index())
            csv2 = seg_summary.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download Segment Summary (CSV)", csv2,
                               "segment_summary.csv", "text/csv")


# ── Main ───────────────────────────────────────────────────────────────
def main():
    rfm = load_rfm()

    if rfm is None:
        st.error("⚠️ No data found. Run: `python -m scripts.run_full_pipeline`")
        return

    orders = load_orders()
    items = load_order_items()
    products = load_products()
    eval_df = load_eval()

    # Header
    st.markdown('<div class="hero-title">🧠 Customer Intelligence Platform</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Intelligent Segmentation & Hybrid Recommender System — Olist E-Commerce</div>', unsafe_allow_html=True)

    # KPIs
    render_kpis(rfm, orders, items)
    st.markdown("<br>", unsafe_allow_html=True)

    # Sidebar
    sidebar_lookup(rfm)

    # Main Tabs
    t1, t2, t3, t4, t5 = st.tabs([
        "📊 Segments",
        "📈 RFM Analysis",
        "📅 Sales Trends",
        "🛒 Products",
        "🔬 Model Eval",
    ])

    with t1:
        tab_segments(rfm)
    with t2:
        tab_rfm(rfm)
    with t3:
        tab_trends(orders, items)
    with t4:
        tab_products(products)
    with t5:
        tab_eval(eval_df)

    st.markdown("---")
    render_export(rfm)


if __name__ == "__main__":
    main()
