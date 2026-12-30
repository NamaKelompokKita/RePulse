"""Kontrak bersama train.py dan app.py: fitur, pembersihan, dan logika bisnis.

Disimpan di satu tempat supaya fitur dan ambang risiko saat training
selalu identik dengan yang dipakai aplikasi.
"""
import numpy as np
import pandas as pd

TARGET = "is_canceled"
LEAKAGE_COLS = ["reservation_status", "reservation_status_date"]

NUMERIC = [
    "lead_time", "adr", "total_nights", "adults", "children",
    "previous_cancellations", "previous_bookings_not_canceled",
    "booking_changes", "days_in_waiting_list", "total_of_special_requests",
]
BINARY = ["is_repeated_guest", "room_mismatch", "has_agent"]
CATEGORICAL = ["hotel", "meal", "market_segment", "deposit_type", "customer_type"]
FEATURES = NUMERIC + BINARY + CATEGORICAL

MEDIUM_FROM, HIGH_FROM = 40.0, 70.0  # batas Risk Score (%)
ACTIONS = {
    "Low": "Pemantauan standar; kirim pengingat check-in otomatis H-3.",
    "Medium": "Kirim pesan konfirmasi pra-kedatangan dan tawarkan insentif komitmen "
              "(mis. early check-in / welcome drink).",
    "High": "Wajib verifikasi deposit/jaminan kartu atau masukkan ke kuota "
            "controlled overbooking.",
}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Isi missing values dan bentuk fitur turunan.

    Menerima format mentah Kaggle maupun format data/sample_bookings.csv
    (yang fitur turunannya sudah jadi).
    """
    df = df.drop(columns=LEAKAGE_COLS, errors="ignore").copy()
    for col, value in {"children": 0, "country": "Unknown", "agent": 0, "company": 0}.items():
        if col in df:
            df[col] = df[col].fillna(value)
    if {"stays_in_weekend_nights", "stays_in_week_nights"} <= set(df.columns):
        df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    if {"reserved_room_type", "assigned_room_type"} <= set(df.columns):
        df["room_mismatch"] = (df["reserved_room_type"] != df["assigned_room_type"]).astype(int)
    if "agent" in df:
        df["has_agent"] = (df["agent"] > 0).astype(int)
    if {"adr", "total_nights"} <= set(df.columns):
        df["estimated_revenue"] = df["adr"] * df["total_nights"]
    return df


def valid_rows(df: pd.DataFrame) -> pd.Series:
    """True untuk baris valid: adr >= 0, ada tamu, dan menginap minimal 1 malam."""
    guests = df["adults"] + df["children"] + (df["babies"] if "babies" in df else 0)
    return (df["adr"] >= 0) & (guests > 0) & (df["total_nights"] > 0)


def risk_tier(score: float) -> str:
    if score >= HIGH_FROM:
        return "High"
    return "Medium" if score >= MEDIUM_FROM else "Low"


def score_bookings(model, df: pd.DataFrame) -> pd.DataFrame:
    """Tambahkan Risk Score, tier, Revenue at Risk, dan rekomendasi aksi."""
    out = df.copy()
    p_cancel = model.predict_proba(out[FEATURES])[:, 1]
    # Dibulatkan lebih dulu agar tier selalu cocok dengan angka yang tampil.
    out["risk_score"] = np.round(p_cancel * 100, 1)
    out["risk_tier"] = out["risk_score"].map(risk_tier)
    out["revenue_at_risk"] = p_cancel * out["adr"] * out["total_nights"]
    out["recommended_action"] = out["risk_tier"].map(ACTIONS)
    return out
