"""RePulse: aplikasi Streamlit untuk prediksi risiko pembatalan reservasi hotel."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from common import (ACTIONS, BINARY, CATEGORICAL, FEATURES, NUMERIC,  # noqa: E402
                    engineer_features, score_bookings, valid_rows)

OUT = ROOT / "outputs"
BADGE = {"Low": ("green", "✅"), "Medium": ("orange", "⚠️"), "High": ("red", "🚨")}
YES_NO = {0: "Tidak", 1: "Ya"}

st.set_page_config(page_title="RePulse - Hotel Booking Risk", page_icon="🏨", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "best_model.joblib")


@st.cache_data
def load_metrics():
    return json.loads((OUT / "metrics_summary.json").read_text(encoding="utf-8"))


def money(value: float) -> str:
    return f"\\${value:,.2f}"  # \$ agar tidak dibaca sebagai LaTeX


def prepare_batch(raw: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Samakan format upload dengan fitur model; kembalikan data valid dan jumlah baris yang dilewati."""
    df = engineer_features(raw)
    missing = [c for c in FEATURES if c not in df]
    if missing:
        raise ValueError("Kolom berikut tidak ada di CSV: " + ", ".join(missing))
    numeric = NUMERIC + BINARY
    df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce")
    df[CATEGORICAL] = df[CATEGORICAL].astype("object")
    df = df.dropna(subset=FEATURES)
    df = df[valid_rows(df)]
    return df, len(raw) - len(df)


def single_tab(model):
    st.subheader("Prediksi risiko satu reservasi")
    with st.form("booking"):
        a, b, c = st.columns(3)
        with a:
            st.markdown("**Reservasi**")
            hotel = st.selectbox("Jenis hotel", ["City Hotel", "Resort Hotel"])
            lead_time = st.number_input("Lead time (hari sebelum check-in)", 0, 800, 90)
            adr = st.number_input("ADR / harga per malam ($)", 0.0, 6000.0, 110.0, step=5.0)
            nights = st.number_input("Total malam", 1, 70, 3)
            adults = st.number_input("Dewasa", 0, 60, 2)
            children = st.number_input("Anak", 0, 10, 0)
        with b:
            st.markdown("**Kanal & ketentuan**")
            segment = st.selectbox("Market segment", ["Online TA", "Offline TA/TO", "Direct", "Corporate",
                                                      "Groups", "Complementary", "Aviation"])
            has_agent = st.selectbox("Lewat agen?", [1, 0], format_func=YES_NO.get)
            deposit = st.selectbox("Tipe deposit", ["No Deposit", "Non Refund", "Refundable"])
            customer = st.selectbox("Tipe pelanggan", ["Transient", "Transient-Party", "Contract", "Group"])
            meal = st.selectbox("Paket makan", ["BB", "HB", "FB", "SC"],
                                help="BB: sarapan, HB: 2x makan, FB: 3x makan, SC: tanpa makan")
            requests = st.number_input("Jumlah permintaan khusus", 0, 5, 0)
        with c:
            st.markdown("**Riwayat tamu**")
            repeated = st.selectbox("Tamu berulang?", [0, 1], format_func=YES_NO.get)
            prev_cancel = st.number_input("Pembatalan sebelumnya", 0, 30, 0)
            prev_ok = st.number_input("Reservasi sebelumnya yang tidak batal", 0, 80, 0)
            changes = st.number_input("Jumlah perubahan reservasi", 0, 25, 0)
            waiting = st.number_input("Hari di waiting list", 0, 400, 0)
            mismatch = st.selectbox("Kamar yang diberikan berbeda dari pesanan?", [0, 1],
                                    format_func=YES_NO.get)
        submitted = st.form_submit_button("Prediksi risiko", type="primary", width="stretch")

    if not submitted:
        return
    if adults + children == 0:
        st.error("Jumlah tamu minimal 1 orang.")
        return
    booking = pd.DataFrame([{
        "lead_time": lead_time, "adr": adr, "total_nights": nights, "adults": adults,
        "children": children, "previous_cancellations": prev_cancel,
        "previous_bookings_not_canceled": prev_ok, "booking_changes": changes,
        "days_in_waiting_list": waiting, "total_of_special_requests": requests,
        "is_repeated_guest": repeated, "room_mismatch": mismatch, "has_agent": has_agent,
        "hotel": hotel, "meal": meal, "market_segment": segment,
        "deposit_type": deposit, "customer_type": customer,
    }])
    result = score_bookings(model, booking).iloc[0]
    tier = result["risk_tier"]
    color, icon = BADGE[tier]
    x, y, z = st.columns(3)
    x.metric("Risk Score", f"{result['risk_score']:.1f}%")
    y.metric("Revenue at Risk", money(result["revenue_at_risk"]),
             help="P(Cancel) × ADR × Total Nights")
    z.metric("Nilai reservasi", money(adr * nights))
    st.progress(min(result["risk_score"] / 100, 1.0))
    st.markdown(f"### :{color}[{icon} {tier} Risk]")
    box = {"Low": st.success, "Medium": st.warning, "High": st.error}[tier]
    box(f"**Rekomendasi aksi:** {ACTIONS[tier]}")


def batch_tab(model):
    st.subheader("Audit risiko banyak reservasi")
    a, b = st.columns([1, 2], vertical_alignment="center")
    if a.button("Load Sample Data (50 Bookings)", type="primary", width="stretch"):
        st.session_state["use_sample"] = True
    upload = b.file_uploader(
        "Atau upload CSV", type="csv", on_change=lambda: st.session_state.update(use_sample=False),
        help="Format data/sample_bookings.csv atau format asli dataset Kaggle")

    try:
        if st.session_state.get("use_sample"):
            raw, source = pd.read_csv(ROOT / "data" / "sample_bookings.csv"), "data sampel"
        elif upload is not None:
            raw, source = pd.read_csv(upload), upload.name
        else:
            st.info("Klik tombol data sampel atau upload CSV untuk memulai audit.")
            return
        df, skipped = prepare_batch(raw)
    except (ValueError, UnicodeDecodeError) as err:
        st.error(f"CSV tidak bisa diproses. {err}")
        return
    if skipped:
        st.warning(f"{skipped:,} baris dilewati karena datanya kosong atau tidak valid.")
    if df.empty:
        st.error("Tidak ada baris valid untuk diprediksi.")
        return

    scored = score_bookings(model, df).sort_values("revenue_at_risk", ascending=False)
    st.caption(f"Sumber: {source}")
    x, y, z = st.columns(3)
    x.metric("Total Bookings", f"{len(scored):,}")
    y.metric("High-Risk Bookings", f"{(scored['risk_tier'] == 'High').sum():,}")
    z.metric("Total Revenue at Risk", money(scored["revenue_at_risk"].sum()))

    first = ["risk_tier", "risk_score", "revenue_at_risk", "recommended_action", "hotel",
             "market_segment", "deposit_type", "lead_time", "adr", "total_nights"]
    view = scored[first].reset_index(drop=True)
    view.index += 1
    st.dataframe(view.head(1000), width="stretch", height=460, column_config={
        "risk_tier": "Risk Tier",
        "risk_score": st.column_config.ProgressColumn("Risk Score", format="%.1f%%", min_value=0, max_value=100),
        "revenue_at_risk": st.column_config.NumberColumn("Revenue at Risk", format="$%.2f"),
        "recommended_action": st.column_config.TextColumn("Rekomendasi Aksi", width="large"),
        "hotel": "Hotel", "market_segment": "Segment", "deposit_type": "Deposit",
        "lead_time": "Lead Time", "total_nights": "Malam",
        "adr": st.column_config.NumberColumn("ADR", format="$%.2f"),
    })
    if len(view) > 1000:
        st.caption("Tabel menampilkan 1.000 reservasi teratas. Hasil lengkap ada di file unduhan.")
    st.download_button("Unduh hasil audit (CSV)", scored.to_csv(index=False).encode("utf-8"),
                       "repulse_audit.csv", "text/csv")


def evaluation_tab(summary):
    st.subheader("Evaluasi model")
    best = summary["best_model"]
    m = summary["models"][best]
    cols = st.columns(4)
    cols[0].metric("Model terpilih", best)
    cols[1].metric("F1-Score", f"{m['f1_score']:.3f}")
    cols[2].metric("ROC-AUC", f"{m['roc_auc']:.3f}")
    cols[3].metric("Revenue at Risk (test set)", f"\\${summary['total_revenue_at_risk'] / 1e6:,.2f} juta")

    table = pd.DataFrame(summary["models"]).T.drop(columns="confusion_matrix").astype(float)
    table.columns = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    st.dataframe(table.style.format("{:.4f}"), width="stretch")
    st.markdown("#### Is it good enough?")
    st.info(summary["is_it_good_enough"])
    st.image(str(OUT / "model_comparison.png"), width="stretch")
    st.image(str(OUT / "confusion_matrices.png"), width="stretch")
    st.image(str(OUT / "top_risk_factors.png"), width="stretch")


st.title("🏨 RePulse")
st.caption("Hotel Booking Risk Prediction: deteksi reservasi berisiko batal sebelum pendapatannya hilang")
model, summary = load_model(), load_metrics()
tab1, tab2, tab3 = st.tabs(["Single Booking Risk Predictor", "Batch Risk Audit (CSV)",
                            "Model Evaluation & Insights"])
with tab1:
    single_tab(model)
with tab2:
    batch_tab(model)
with tab3:
    evaluation_tab(summary)
