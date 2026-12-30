"""RePulse: cleaning, training 3 model, evaluasi, dan ekspor aset.

Jalankan dari root proyek:  python src/train.py
"""
import json
import shutil
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

from common import (BINARY, CATEGORICAL, FEATURES, LEAKAGE_COLS, NUMERIC, TARGET,
                    engineer_features, score_bookings, valid_rows)

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT, MODELS = ROOT / "data", ROOT / "outputs", ROOT / "models"
RAW_CSV = DATA / "hotel_bookings.csv"
SEED = 42

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
SERIES = ["#257de0", "#f47230", "#00b894"]
UP, DOWN = "#ec4647", "#257de0"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#0e3d7e"])


class Tee:
    """Tulis ke terminal sekaligus ke file log."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)

    def flush(self):
        for s in self.streams:
            s.flush()


def section(title):
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def locate_dataset() -> Path:
    """Pakai data/hotel_bookings.csv; jika belum ada, cari CSV hotel di proyek."""
    if RAW_CSV.exists():
        return RAW_CSV
    for path in [*ROOT.glob("*.csv"), *DATA.glob("*.csv")]:
        if {TARGET, "reservation_status"} <= set(pd.read_csv(path, nrows=0).columns):
            DATA.mkdir(exist_ok=True)
            shutil.copy(path, RAW_CSV)
            print(f"Dataset ditemukan di {path.name}, disalin ke data/hotel_bookings.csv")
            return RAW_CSV
    sys.exit("Dataset tidak ditemukan. Taruh hotel_bookings.csv di folder data/.")


def load_clean() -> pd.DataFrame:
    section("1. DATA & PRE-PROCESSING")
    raw = pd.read_csv(locate_dataset())
    print(f"Baris sebelum cleaning : {len(raw):,} ({raw.shape[1]} kolom)")
    missing = raw.isna().sum()
    print(f"Missing values         : {missing[missing > 0].to_dict()}")
    df = engineer_features(raw)
    assert not set(LEAKAGE_COLS) & set(df.columns)
    print(f"Kolom leakage dibuang  : {LEAKAGE_COLS}")
    df = df[valid_rows(df)]
    print(f"Baris sesudah cleaning : {len(df):,} ({len(raw) - len(df):,} baris tidak valid dihapus)")
    share = df[TARGET].value_counts(normalize=True)
    print(f"Proporsi kelas         : 0 = Tidak Batal {share[0]:.2%} | 1 = Batal {share[1]:.2%}")
    print(f"Fitur model ({len(FEATURES)})       : {FEATURES}")
    return df


def build_models() -> dict:
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Naive Bayes": GaussianNB(),
        "SVM (Linear)": CalibratedClassifierCV(LinearSVC(random_state=SEED, dual="auto"), cv=3),
    }

    def preprocessor():
        return ColumnTransformer([
            ("num", StandardScaler(), NUMERIC),
            ("bin", "passthrough", BINARY),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ], verbose_feature_names_out=False)

    return {name: Pipeline([("prep", preprocessor()), ("model", clf)])
            for name, clf in classifiers.items()}


def evaluate(name, pipe, X_test, y_test) -> dict:
    pred = pipe.predict(X_test)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_test, pred).ravel())
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1_score": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1]),
    }
    print(f"\n--- {name} ---")
    print(classification_report(y_test, pred, target_names=["Tidak Batal", "Batal"], digits=4))
    print(f"ROC-AUC: {metrics['roc_auc']:.4f} | Confusion Matrix: TN={tn:,} FP={fp:,} FN={fn:,} TP={tp:,}")
    return {**{k: round(float(v), 4) for k, v in metrics.items()},
            "confusion_matrix": {"TN": tn, "FP": fp, "FN": fn, "TP": tp}}


def verdict(name, m, baseline) -> str:
    level = ("Cukup baik sebagai alat bantu prioritas" if m["roc_auc"] >= 0.8 and m["accuracy"] > baseline + 0.05
             else "Belum cukup baik untuk dipakai operasional")
    return (
        f"{level}, tetapi bukan untuk keputusan otomatis penuh. {name} mencapai akurasi "
        f"{m['accuracy']:.1%}, dibanding {baseline:.1%} jika semua reservasi ditebak tidak batal, "
        f"dengan ROC-AUC {m['roc_auc']:.3f}. Dari reservasi yang diprediksi batal, "
        f"{m['precision']:.1%} memang batal (precision), dan model menangkap {m['recall']:.1%} dari seluruh "
        f"pembatalan (recall). Artinya {1 - m['recall']:.1%} pembatalan masih lolos, sehingga keputusan "
        f"akhir tetap perlu ditinjau revenue manager."
    )


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, colors=MUTED)
    ax.set_axisbelow(True)


def save(fig, filename):
    fig.savefig(OUT / filename, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_confusion(results, n_test):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    vmax = max(max(m["confusion_matrix"].values()) for m in results.values())
    for ax, (name, m) in zip(axes, results.items()):
        c = m["confusion_matrix"]
        grid = np.array([[c["TN"], c["FP"]], [c["FN"], c["TP"]]])
        ax.imshow(grid, cmap=BLUES, vmin=0, vmax=vmax)
        for (i, j), v in np.ndenumerate(grid):
            tag = [["TN", "FP"], ["FN", "TP"]][i][j]
            ax.text(j, i, f"{v:,}\n{tag} · {v / n_test:.1%}", ha="center", va="center",
                    fontsize=12, color="white" if v > vmax * 0.55 else INK)
        ax.set_title(f"{name}\nF1 = {m['f1_score']:.3f}", fontsize=13, color=INK, fontweight="bold")
        ax.set_xticks([0, 1], ["Tidak Batal", "Batal"])
        ax.set_yticks([0, 1], ["Tidak Batal", "Batal"], rotation=90, va="center")
        ax.set_xlabel("Prediksi", color=MUTED)
        ax.set_ylabel("Aktual", color=MUTED)
        ax.set_xticks([0.5], minor=True)
        ax.set_yticks([0.5], minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0, colors=MUTED)
        ax.spines[:].set_visible(False)
    fig.suptitle(f"Confusion Matrix pada test set ({n_test:,} reservasi)", fontsize=15, color=INK, y=1.04)
    fig.tight_layout()
    save(fig, "confusion_matrices.png")


def plot_comparison(results):
    keys = ["accuracy", "precision", "recall", "f1_score"]
    fig, ax = plt.subplots(figsize=(10, 5))
    x, step = np.arange(len(keys)), 0.24
    for i, (name, m) in enumerate(results.items()):
        vals = [m[k] for k in keys]
        pos = x + (i - 1) * step
        ax.bar(pos, vals, width=step - 0.02, color=SERIES[i], label=name)
        for p, v in zip(pos, vals):
            ax.text(p, v + 0.012, f"{v:.3f}", ha="center", fontsize=9.5, color=INK)
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x, ["Accuracy", "Precision", "Recall", "F1-Score"], fontsize=12, color=INK)
    ax.set_title("Perbandingan performa 3 model (test set)", loc="left", fontsize=15,
                 color=INK, fontweight="bold", pad=36)
    ax.legend(ncols=3, frameon=False, loc="lower left", bbox_to_anchor=(-0.01, 1.0), labelcolor=INK)
    save(fig, "model_comparison.png")


def plot_risk_factors(pipe) -> pd.Series:
    coef = pd.Series(pipe["model"].coef_[0], index=pipe["prep"].get_feature_names_out())
    top = coef.reindex(coef.abs().sort_values(ascending=False).index)[:10]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    y = np.arange(len(top))[::-1]
    ax.barh(y, top, height=0.6, color=[UP if v > 0 else DOWN for v in top])
    pad = top.abs().max() * 0.02
    for yi, v in zip(y, top):
        ax.text(v + (pad if v > 0 else -pad), yi, f"{v:+.2f}", va="center",
                ha="left" if v > 0 else "right", fontsize=10, color=INK)
    style(ax)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.margins(x=0.12)
    ax.set_yticks(y, top.index, color=INK, fontsize=11)
    ax.set_xlabel("Koefisien Logistic Regression (fitur numerik: per 1 standar deviasi)", color=MUTED)
    ax.set_title("Top 10 faktor paling berpengaruh terhadap pembatalan", loc="left",
                 fontsize=15, color=INK, fontweight="bold", pad=36)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (UP, DOWN)]
    ax.legend(handles, ["Menaikkan risiko batal", "Menurunkan risiko batal"], ncols=2,
              frameon=False, loc="lower left", bbox_to_anchor=(-0.01, 1.0), labelcolor=INK)
    save(fig, "top_risk_factors.png")
    return top


def main():
    start = time.time()
    print("RePulse - Hotel Booking Risk Prediction | Execution Log")
    df = load_clean()

    train, test = train_test_split(df, test_size=0.2, stratify=df[TARGET], random_state=SEED)
    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]
    print(f"Split 80:20 stratified : train {len(train):,} | test {len(test):,}")

    section("2. TRAINING & EVALUASI 3 MODEL (TEST SET)")
    models, results = build_models(), {}
    for name, pipe in models.items():
        t0 = time.time()
        pipe.fit(X_train, y_train)
        seconds = time.time() - t0
        results[name] = evaluate(name, pipe, X_test, y_test)
        print(f"Waktu training: {seconds:.1f} detik")

    section("3. PERBANDINGAN & MODEL PEMENANG")
    table = pd.DataFrame(results).T.drop(columns="confusion_matrix").astype(float)
    print(table.to_string(float_format="{:.4f}".format))
    best = max(results, key=lambda n: (results[n]["f1_score"], results[n]["roc_auc"]))
    baseline = float((y_test == 0).mean())
    conclusion = verdict(best, results[best], baseline)
    print(f"\nModel pemenang (F1-Score tertinggi): {best}")
    print(f"\nIs it good enough?\n{conclusion}")

    MODELS.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    model_path = MODELS / "best_model.joblib"
    joblib.dump(models[best], model_path, compress=3)
    size_mb = model_path.stat().st_size / 1e6
    assert size_mb < 5, f"Model terlalu besar: {size_mb:.1f} MB"

    section("4. REVENUE AT RISK (TEST SET)")
    scored = score_bookings(models[best], test)
    total_rar = float(scored["revenue_at_risk"].sum())
    actual_lost = float(scored.loc[scored[TARGET] == 1, "estimated_revenue"].sum())
    tiers = {t: int((scored["risk_tier"] == t).sum()) for t in ("Low", "Medium", "High")}
    print(f"Total nilai reservasi             : ${scored['estimated_revenue'].sum():,.2f}")
    print(f"Total Revenue at Risk (prediksi)  : ${total_rar:,.2f}")
    print(f"Nilai reservasi yang aktual batal : ${actual_lost:,.2f}")
    print(f"Jumlah per tier                   : {tiers}")
    tier_rate = scored.groupby("risk_tier")[TARGET].mean()
    print("Tingkat batal aktual per tier     : "
          + ", ".join(f"{t} {tier_rate[t]:.1%}" for t in tiers if t in tier_rate))
    print("\n5 contoh hasil prediksi:")
    cols = ["hotel", "lead_time", "deposit_type", "adr", "total_nights", "risk_score",
            "risk_tier", "revenue_at_risk", TARGET]
    print(scored.sample(5, random_state=SEED)[cols].to_string(index=False, float_format="{:.2f}".format))

    section("5. EKSPOR ASET")
    plot_confusion(results, len(test))
    plot_comparison(results)
    top = plot_risk_factors(models["Logistic Regression"])
    print("Top 10 koefisien Logistic Regression:")
    print(top.to_string(float_format="{:+.3f}".format))
    test[FEATURES + ["estimated_revenue"]].sample(50, random_state=SEED).to_csv(
        DATA / "sample_bookings.csv", index=False)

    summary = {
        "best_model": best,
        "selection_rule": "F1-Score tertinggi pada test set (seri: ROC-AUC tertinggi)",
        "models": results,
        "majority_class_baseline_accuracy": round(baseline, 4),
        "is_it_good_enough": conclusion,
        "rows": {"clean": len(df), "train": len(train), "test": len(test)},
        "total_booking_value": round(float(scored["estimated_revenue"].sum()), 2),
        "total_revenue_at_risk": round(total_rar, 2),
        "actual_canceled_value": round(actual_lost, 2),
        "risk_tier_counts": tiers,
    }
    (OUT / "metrics_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nTersimpan: models/best_model.joblib ({size_mb:.3f} MB), 3 grafik PNG, "
          "metrics_summary.json, execution_log.txt, data/sample_bookings.csv")
    print(f"Selesai dalam {time.time() - start:.1f} detik.")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # aman di terminal Windows
    with open(OUT / "execution_log.txt", "w", encoding="utf-8") as log:
        terminal = sys.stdout
        sys.stdout = Tee(terminal, log)
        try:
            main()
        finally:
            sys.stdout = terminal
