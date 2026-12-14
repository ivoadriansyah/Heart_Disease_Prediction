"""Aplikasi web Streamlit untuk prediksi risiko penyakit jantung menggunakan model terlatih."""

from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import Any
import warnings

import streamlit as st

MISSING_IMPORT_ERROR: str | None = None
try:
    import imblearn  # noqa: F401 - wajib diimpor agar pipeline imbalanced-learn pada file joblib dapat dimuat
    import joblib
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    import sklearn
    import xgboost
    import xgboost.core
except ModuleNotFoundError as exc:
    MISSING_IMPORT_ERROR = str(exc)

st.set_page_config(
    page_title="Prediksi Penyakit Jantung",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MODEL_PATH = Path(__file__).resolve().parent / "heart_disease_soft_voting_oversampling.joblib"
REQUIRED_ARTIFACT_KEYS = ("model", "model_name", "threshold", "feature_names", "class_labels")
EXPECTED_FEATURE_NAMES = [
    "age",
    "sex",
    "chest pain type",
    "resting bp s",
    "cholesterol",
    "fasting blood sugar",
    "resting ecg",
    "max heart rate",
    "exercise angina",
    "oldpeak",
    "ST slope",
]

SEX_LABELS: dict[int, str] = {
    1: "Laki-laki (1)",
    0: "Perempuan (0)",
}

CHEST_PAIN_LABELS: dict[int, str] = {
    1: "Typical angina (Nyeri dada khas jantung)",
    2: "Atypical angina (Nyeri dada tidak khas)",
    3: "Non-anginal pain (Nyeri dada non-jantung)",
    4: "Asymptomatic (Tanpa gejala nyeri dada)",
}

FASTING_BS_LABELS: dict[int, str] = {
    0: "≤ 120 mg/dl (Normal)",
    1: "> 120 mg/dl (Gula darah puasa tinggi)",
}

RESTING_ECG_LABELS: dict[int, str] = {
    0: "Normal (0)",
    1: "Kelainan gelombang ST-T (1)",
    2: "Hipertrofi ventrikel kiri (2)",
}

EXERCISE_ANGINA_LABELS: dict[int, str] = {
    0: "Tidak (0)",
    1: "Ya (1)",
}

ST_SLOPE_LABELS: dict[int, str] = {
    1: "Upsloping (Menanjak) (1)",
    2: "Flat (Datar) (2)",
    3: "Downsloping (Menurun) (3)",
}

BASE_MODEL_DISPLAY_NAMES: dict[str, str] = {
    "xgb": "XGBoost (xgb)",
    "et": "Extra Trees (et)",
    "rf": "Random Forest (rf)",
}

DISCLAIMER_TEXT = (
    "Aplikasi ini hanya alat bantu edukasi dan skrining awal, BUKAN pengganti diagnosis dokter. "
    "Hasil prediksi tidak boleh dijadikan dasar keputusan medis. "
    "Segera konsultasikan kondisi kesehatan Anda ke dokter atau tenaga medis profesional."
)


def inject_custom_css() -> None:
    """Menambahkan CSS ringan agar tata letak rapi dan profesional."""
    st.markdown(
        """
        <style>
        .main-header {
            padding: 1.2rem 1.5rem;
            border-radius: 12px;
            background: linear-gradient(135deg, #fff5f5 0%, #ffffff 100%);
            border: 1px solid #f2d7d5;
            margin-bottom: 1rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 2rem;
            color: #922b21;
        }
        .main-header p {
            margin: 0.4rem 0 0 0;
            color: #4a5568;
            font-size: 1rem;
        }
        .result-banner-normal {
            padding: 1.1rem 1.4rem;
            border-radius: 12px;
            background-color: #eafaf1;
            border-left: 6px solid #1e8449;
            color: #145a32;
            margin-bottom: 1rem;
        }
        .result-banner-risk {
            padding: 1.1rem 1.4rem;
            border-radius: 12px;
            background-color: #fdedec;
            border-left: 6px solid #c0392b;
            color: #78281f;
            margin-bottom: 1rem;
        }
        .result-banner-title {
            font-size: 1.35rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
        }
        .result-banner-sub {
            font-size: 0.96rem;
            margin: 0;
        }
        .disclaimer-box {
            padding: 0.9rem 1.1rem;
            border-radius: 10px;
            background-color: #fef9e7;
            border: 1px solid #f7dc6f;
            color: #7d6608;
            font-size: 0.92rem;
            margin: 0.75rem 0 1.1rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _parse_ubjson_config_and_model(buf: bytes) -> tuple[dict[str, Any], bytes]:
    """Memisahkan sub-objek Config (JSON dict) dan Model (UBJSON bytes) dari buffer Booster."""
    pos = 0

    def read_int_len() -> int:
        nonlocal pos
        marker = chr(buf[pos])
        pos += 1
        if marker in ("i", "U"):
            val = struct.unpack("b" if marker == "i" else "B", buf[pos : pos + 1])[0]
            pos += 1
            return int(val)
        if marker == "I":
            val = struct.unpack(">h", buf[pos : pos + 2])[0]
            pos += 2
            return int(val)
        if marker == "l":
            val = struct.unpack(">i", buf[pos : pos + 4])[0]
            pos += 4
            return int(val)
        if marker == "L":
            val = struct.unpack(">q", buf[pos : pos + 8])[0]
            pos += 8
            return int(val)
        raise ValueError(f"Marker panjang UBJSON tidak dikenal: {marker!r}")

    def parse_value() -> Any:
        nonlocal pos
        marker = chr(buf[pos])
        pos += 1
        if marker in ("Z", "N"):
            return None
        if marker == "T":
            return True
        if marker == "F":
            return False
        if marker in ("i", "U"):
            val = struct.unpack("b" if marker == "i" else "B", buf[pos : pos + 1])[0]
            pos += 1
            return int(val)
        if marker == "I":
            val = struct.unpack(">h", buf[pos : pos + 2])[0]
            pos += 2
            return int(val)
        if marker == "l":
            val = struct.unpack(">i", buf[pos : pos + 4])[0]
            pos += 4
            return int(val)
        if marker == "L":
            val = struct.unpack(">q", buf[pos : pos + 8])[0]
            pos += 8
            return int(val)
        if marker == "d":
            val = struct.unpack(">f", buf[pos : pos + 4])[0]
            pos += 4
            return float(val)
        if marker == "D":
            val = struct.unpack(">d", buf[pos : pos + 8])[0]
            pos += 8
            return float(val)
        if marker == "S":
            length = read_int_len()
            raw_str = buf[pos : pos + length]
            pos += length
            return raw_str.decode("utf-8", "replace")
        if marker == "{":
            obj: dict[str, Any] = {}
            if chr(buf[pos]) == "#":
                pos += 1
                count = read_int_len()
                for _ in range(count):
                    key_len = read_int_len()
                    key = buf[pos : pos + key_len].decode("utf-8")
                    pos += key_len
                    obj[key] = parse_value()
            else:
                while chr(buf[pos]) != "}":
                    key_len = read_int_len()
                    key = buf[pos : pos + key_len].decode("utf-8")
                    pos += key_len
                    obj[key] = parse_value()
                pos += 1
            return obj
        if marker == "[":
            arr: list[Any] = []
            if chr(buf[pos]) == "$":
                pos += 1
                elem_type = chr(buf[pos])
                pos += 2  # lewati '#'
                count = read_int_len()
                elem_sizes = {"i": 1, "U": 1, "I": 2, "l": 4, "L": 8, "d": 4, "D": 8}
                pos += count * elem_sizes[elem_type]
                return arr
            if chr(buf[pos]) == "#":
                pos += 1
                count = read_int_len()
                for _ in range(count):
                    arr.append(parse_value())
                return arr
            while chr(buf[pos]) != "]":
                arr.append(parse_value())
            pos += 1
            return arr
        raise ValueError(f"Token UBJSON tidak dikenal: {marker!r}")

    if chr(buf[pos]) != "{":
        raise ValueError("Header UBJSON Booster tidak valid.")
    pos += 1
    if chr(buf[pos]) == "#":
        pos += 1
        pair_count = read_int_len()
    else:
        pair_count = None

    config_dict: dict[str, Any] | None = None
    model_ubj: bytes | None = None
    parsed_pairs = 0
    while (pair_count is not None and parsed_pairs < pair_count) or (
        pair_count is None and chr(buf[pos]) != "}"
    ):
        key_len = read_int_len()
        key = buf[pos : pos + key_len].decode("utf-8")
        pos += key_len
        if key == "Config":
            config_dict = parse_value()
        elif key == "Model":
            model_ubj = buf[pos:-1]
            break
        else:
            parse_value()
        parsed_pairs += 1

    if config_dict is None or model_ubj is None:
        raise ValueError("Bagian 'Config' atau 'Model' tidak ditemukan pada buffer XGBoost.")
    return config_dict, model_ubj


def _load_joblib_with_xgb_compat(model_path: Path) -> Any:
    """Memuat joblib dengan fallback kompatibilitas rng_state lintas OS untuk XGBoost Booster."""
    orig_setstate = xgboost.core.Booster.__setstate__

    def compat_setstate(self: xgboost.core.Booster, state: dict[str, Any]) -> None:
        raw_handle = state.get("handle")
        try:
            orig_setstate(self, dict(state))
            return
        except xgboost.core.XGBoostError as exc:
            # XGBoost menyimpan std::mt19937 rng_state dengan format C++ STL berbeda antara Linux dan Windows
            if "input stream corrupted" not in str(exc) or not isinstance(
                raw_handle, (bytes, bytearray)
            ):
                raise

        cfg, model_ubj = _parse_ubjson_config_and_model(bytes(raw_handle))
        booster = xgboost.core.Booster()
        booster.load_model(bytearray(model_ubj))
        try:
            fresh_cfg = json.loads(booster.save_config())
            cfg["learner"]["generic_param"]["rng_state"] = fresh_cfg["learner"]["generic_param"][
                "rng_state"
            ]
            booster.load_config(json.dumps(cfg))
        except Exception:
            pass

        updated_state = dict(state)
        updated_state["handle"] = booster.handle
        booster.handle = None
        self.__dict__.update(updated_state)

    xgboost.core.Booster.__setstate__ = compat_setstate  # type: ignore[method-assign]
    try:
        return joblib.load(model_path)
    finally:
        xgboost.core.Booster.__setstate__ = orig_setstate  # type: ignore[method-assign]


@st.cache_resource(show_spinner="Memuat model terlatih...")
def load_model(model_path: Path = MODEL_PATH) -> tuple[dict[str, Any], list[str]]:
    """Memuat artefak model dari file joblib dan memvalidasi strukturnya."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"File model tidak ditemukan di: {model_path}. "
            "Pastikan file 'heart_disease_soft_voting_oversampling.joblib' berada satu folder dengan app.py."
        )

    captured_warnings: list[str] = []
    with warnings.catch_warnings(record=True) as recorded_warnings:
        warnings.simplefilter("always")
        artifact = _load_joblib_with_xgb_compat(model_path)

        for item in recorded_warnings:
            msg = str(item.message).splitlines()[0]
            if any(
                keyword in msg.lower()
                for keyword in ("version", "inconsistent", "serialized", "pickle", "xgboost")
            ):
                captured_warnings.append(f"{item.category.__name__}: {msg}")

    if not isinstance(artifact, dict):
        raise ValueError(
            f"Format file model tidak valid: diharapkan dictionary, tetapi ditemukan {type(artifact).__name__}."
        )

    missing_keys = [key for key in REQUIRED_ARTIFACT_KEYS if key not in artifact]
    if missing_keys:
        raise KeyError(
            f"Artefak model tidak lengkap. Key yang hilang: {', '.join(missing_keys)}."
        )

    model = artifact["model"]
    if not hasattr(model, "predict_proba"):
        raise TypeError("Objek 'model' di dalam file joblib tidak mendukung metode predict_proba().")

    feature_names = list(artifact["feature_names"])
    if feature_names != EXPECTED_FEATURE_NAMES:
        raise ValueError(
            "Daftar fitur pada artefak model tidak sesuai dengan form aplikasi. "
            f"Diharapkan {EXPECTED_FEATURE_NAMES}, ditemukan {feature_names}."
        )

    unique_warnings = list(dict.fromkeys(captured_warnings))
    return artifact, unique_warnings


def validate_inputs(user_inputs: dict[str, Any]) -> list[str]:
    """Memvalidasi nilai input pengguna sebelum dikirim ke model."""
    errors: list[str] = []

    numeric_bounds: dict[str, tuple[float, float, str]] = {
        "age": (20, 100, "Usia"),
        "resting bp s": (80, 220, "Tekanan darah istirahat"),
        "cholesterol": (100, 600, "Kolesterol"),
        "max heart rate": (60, 220, "Detak jantung maksimum"),
        "oldpeak": (0.0, 7.0, "Oldpeak"),
    }
    discrete_options: dict[str, tuple[set[int], str]] = {
        "sex": ({0, 1}, "Jenis kelamin"),
        "chest pain type": ({1, 2, 3, 4}, "Tipe nyeri dada"),
        "fasting blood sugar": ({0, 1}, "Gula darah puasa"),
        "resting ecg": ({0, 1, 2}, "Hasil EKG istirahat"),
        "exercise angina": ({0, 1}, "Angina akibat olahraga"),
        "ST slope": ({1, 2, 3}, "Kemiringan segmen ST"),
    }

    for key in EXPECTED_FEATURE_NAMES:
        if key not in user_inputs or user_inputs[key] is None:
            errors.append(f"Input '{key}' belum diisi.")
            continue

        value = user_inputs[key]
        if not isinstance(value, (int, float, np.number)) or not np.isfinite(float(value)):
            errors.append(f"Input '{key}' harus berupa angka yang valid.")
            continue

        if key in numeric_bounds:
            min_val, max_val, label = numeric_bounds[key]
            if not (min_val <= float(value) <= max_val):
                errors.append(f"{label} harus berada pada rentang {min_val}–{max_val}.")

        if key in discrete_options:
            allowed_vals, label = discrete_options[key]
            if int(value) not in allowed_vals or float(value) != int(value):
                errors.append(f"Pilihan untuk {label} tidak valid.")

    return errors


def build_input_df(user_inputs: dict[str, Any], feature_names: list[str]) -> pd.DataFrame:
    """Membangun DataFrame 1 baris dengan nama dan urutan kolom persis sesuai model."""
    row: dict[str, int | float] = {}
    for col in feature_names:
        raw_val = user_inputs[col]
        row[col] = float(raw_val) if col == "oldpeak" else int(raw_val)
    return pd.DataFrame([row], columns=feature_names)


def _lookup_class_label(class_labels: dict[Any, str], class_idx: int) -> str:
    """Mengambil label kelas dari dictionary class_labels secara aman."""
    if class_idx in class_labels:
        return str(class_labels[class_idx])
    if str(class_idx) in class_labels:
        return str(class_labels[str(class_idx)])
    return "Penyakit Jantung" if class_idx == 1 else "Normal"


def predict(artifact: dict[str, Any], input_df: pd.DataFrame) -> dict[str, Any]:
    """Menjalankan prediksi probabilitas dan membandingkannya dengan threshold dari file model."""
    model = artifact["model"]
    threshold = float(artifact["threshold"])
    class_labels = artifact["class_labels"]

    probability = float(model.predict_proba(input_df)[:, 1][0])
    predicted_class = 1 if probability >= threshold else 0
    predicted_label = _lookup_class_label(class_labels, predicted_class)

    base_model_results: list[dict[str, Any]] = []
    named_estimators = getattr(model, "named_estimators_", {})
    for est_key, estimator in named_estimators.items():
        est_prob = float(estimator.predict_proba(input_df)[:, 1][0])
        est_pred = 1 if est_prob >= threshold else 0
        base_model_results.append(
            {
                "key": est_key,
                "name": BASE_MODEL_DISPLAY_NAMES.get(est_key, est_key),
                "probability": est_prob,
                "predicted_class": est_pred,
                "predicted_label": _lookup_class_label(class_labels, est_pred),
            }
        )

    return {
        "probability": probability,
        "predicted_class": predicted_class,
        "predicted_label": predicted_label,
        "threshold": threshold,
        "base_models": base_model_results,
    }


def create_gauge_chart(probability_pct: float, threshold_pct: float) -> go.Figure:
    """Membuat gauge chart Plotly dengan zona hijau (<30%), kuning (30-60%), merah (>60%)."""
    if probability_pct < 30:
        bar_color = "#1e8449"
    elif probability_pct <= 60:
        bar_color = "#d4ac0d"
    else:
        bar_color = "#c0392b"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability_pct,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 36}},
            title={"text": "Probabilitas Risiko Penyakit Jantung", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#2c3e50"},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "white",
                "borderwidth": 1,
                "bordercolor": "#d5dbdb",
                "steps": [
                    {"range": [0, 30], "color": "#d4efdf"},
                    {"range": [30, 60], "color": "#fcf3cf"},
                    {"range": [60, 100], "color": "#fadbd8"},
                ],
                "threshold": {
                    "line": {"color": "#1b2631", "width": 3},
                    "thickness": 0.8,
                    "value": threshold_pct,
                },
            },
        )
    )
    fig.update_layout(
        height=300,
        margin=dict(l=25, r=25, t=55, b=15),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_summary_table(user_inputs: dict[str, Any]) -> pd.DataFrame:
    """Menyusun tabel ringkasan input pengguna dengan tipe kolom konsisten."""
    rows = [
        ("Usia", f"{int(user_inputs['age'])} tahun", str(int(user_inputs["age"]))),
        ("Jenis Kelamin", SEX_LABELS[int(user_inputs["sex"])], str(int(user_inputs["sex"]))),
        (
            "Tipe Nyeri Dada",
            CHEST_PAIN_LABELS[int(user_inputs["chest pain type"])],
            str(int(user_inputs["chest pain type"])),
        ),
        (
            "Tekanan Darah Istirahat",
            f"{int(user_inputs['resting bp s'])} mmHg",
            str(int(user_inputs["resting bp s"])),
        ),
        (
            "Kolesterol Total",
            f"{int(user_inputs['cholesterol'])} mg/dl",
            str(int(user_inputs["cholesterol"])),
        ),
        (
            "Gula Darah Puasa",
            FASTING_BS_LABELS[int(user_inputs["fasting blood sugar"])],
            str(int(user_inputs["fasting blood sugar"])),
        ),
        (
            "Hasil EKG Istirahat",
            RESTING_ECG_LABELS[int(user_inputs["resting ecg"])],
            str(int(user_inputs["resting ecg"])),
        ),
        (
            "Detak Jantung Maksimum",
            f"{int(user_inputs['max heart rate'])} bpm",
            str(int(user_inputs["max heart rate"])),
        ),
        (
            "Angina Saat Olahraga",
            EXERCISE_ANGINA_LABELS[int(user_inputs["exercise angina"])],
            str(int(user_inputs["exercise angina"])),
        ),
        ("Oldpeak (Depresi ST)", f"{float(user_inputs['oldpeak']):.1f}", f"{float(user_inputs['oldpeak']):.1f}"),
        (
            "Kemiringan Segmen ST",
            ST_SLOPE_LABELS[int(user_inputs["ST slope"])],
            str(int(user_inputs["ST slope"])),
        ),
    ]
    return pd.DataFrame(rows, columns=["Parameter Klinis", "Keterangan Input", "Nilai Numerik Model"])


def get_rule_based_risk_factors(user_inputs: dict[str, Any]) -> list[tuple[str, str]]:
    """Menghasilkan peringatan sederhana berbasis aturan umum (bukan penjelasan model)."""
    findings: list[tuple[str, str]] = []

    bp = int(user_inputs["resting bp s"])
    if bp >= 140:
        findings.append(
            (
                "warning",
                f"Tekanan darah sistolik tinggi ({bp} mmHg ≥ 140 mmHg), termasuk kategori hipertensi menurut batas skrining umum.",
            )
        )
    elif bp >= 130:
        findings.append(
            (
                "info",
                f"Tekanan darah sistolik sedikit meningkat ({bp} mmHg, rentang 130–139 mmHg).",
            )
        )

    chol = int(user_inputs["cholesterol"])
    if chol >= 240:
        findings.append(
            (
                "warning",
                f"Kadar kolesterol total tinggi ({chol} mg/dl ≥ 240 mg/dl).",
            )
        )
    elif chol >= 200:
        findings.append(
            (
                "info",
                f"Kadar kolesterol total berada pada batas ambang tinggi ({chol} mg/dl, rentang 200–239 mg/dl).",
            )
        )

    if int(user_inputs["fasting blood sugar"]) == 1:
        findings.append(
            (
                "warning",
                "Gula darah puasa > 120 mg/dl, yang perlu dipantau karena berkaitan dengan risiko metabolik dan kardiovaskular.",
            )
        )

    oldpeak = float(user_inputs["oldpeak"])
    if oldpeak >= 2.0:
        findings.append(
            (
                "warning",
                f"Nilai oldpeak tinggi ({oldpeak:.1f} ≥ 2.0), menandakan depresi segmen ST yang cukup besar saat aktivitas.",
            )
        )
    elif oldpeak >= 1.0:
        findings.append(
            (
                "info",
                f"Nilai oldpeak sedang ({oldpeak:.1f}, antara 1.0–1.9), menunjukkan adanya perubahan segmen ST saat uji aktivitas.",
            )
        )

    if int(user_inputs["exercise angina"]) == 1:
        findings.append(
            (
                "warning",
                "Muncul nyeri dada (angina) saat olahraga/aktivitas fisik.",
            )
        )

    st_slope = int(user_inputs["ST slope"])
    if st_slope in (2, 3):
        findings.append(
            (
                "warning",
                f"Kemiringan segmen ST bertipe {ST_SLOPE_LABELS[st_slope]}, yang secara klinis sering memerlukan evaluasi lanjutan.",
            )
        )

    if int(user_inputs["resting ecg"]) != 0:
        findings.append(
            (
                "info",
                f"Hasil EKG istirahat menunjukkan: {RESTING_ECG_LABELS[int(user_inputs['resting ecg'])]}.",
            )
        )

    if int(user_inputs["chest pain type"]) == 1:
        findings.append(
            (
                "warning",
                "Nyeri dada bertipe Typical angina (nyeri dada khas jantung).",
            )
        )
    elif int(user_inputs["chest pain type"]) == 4:
        findings.append(
            (
                "info",
                "Kategori nyeri dada Asymptomatic (tanpa gejala nyeri dada); kondisi tanpa keluhan tidak selalu berarti bebas risiko.",
            )
        )

    age = int(user_inputs["age"])
    if age >= 55:
        findings.append(
            (
                "info",
                f"Usia {age} tahun (≥ 55 tahun); risiko penyakit kardiovaskular umumnya meningkat seiring bertambahnya usia.",
            )
        )

    return findings


def render_disclaimer(location_label: str = "Perhatian Medis") -> None:
    """Menampilkan disclaimer medis dengan jelas."""
    st.markdown(
        f"""
        <div class="disclaimer-box">
            <strong>⚠️ {location_label}:</strong> {DISCLAIMER_TEXT}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_input_form() -> tuple[bool, dict[str, Any]]:
    """Menampilkan form input 2 kolom di halaman utama."""
    with st.form("heart_prediction_form", clear_on_submit=False):
        st.subheader("Masukkan Data Klinis Pasien")
        st.caption(
            "Anda tidak perlu mengunggah dataset. Cukup masukkan nilai atribut pasien di bawah ini lalu klik Prediksi."
        )
        col1, col2 = st.columns(2, gap="large")

        with col1:
            age = st.number_input(
                "Usia (tahun)",
                min_value=20,
                max_value=100,
                value=50,
                step=1,
                help="Usia pasien dalam tahun (rentang 20–100 tahun).",
            )
            sex = st.selectbox(
                "Jenis Kelamin",
                options=list(SEX_LABELS.keys()),
                format_func=lambda x: SEX_LABELS[x],
                help="Jenis kelamin biologis pasien.",
            )
            chest_pain_type = st.selectbox(
                "Tipe Nyeri Dada",
                options=list(CHEST_PAIN_LABELS.keys()),
                format_func=lambda x: CHEST_PAIN_LABELS[x],
                help=(
                    "Kategori keluhan nyeri dada: Typical angina (nyeri khas jantung), "
                    "Atypical angina (tidak khas), Non-anginal (bukan nyeri jantung), "
                    "atau Asymptomatic (tanpa keluhan nyeri dada)."
                ),
            )
            resting_bp = st.number_input(
                "Tekanan Darah Istirahat (mmHg)",
                min_value=80,
                max_value=220,
                value=120,
                step=1,
                help="Tekanan darah sistolik (angka atas tensi) saat istirahat. Normal umumnya sekitar 90–120 mmHg.",
            )
            cholesterol = st.number_input(
                "Kolesterol Total (mg/dl)",
                min_value=100,
                max_value=600,
                value=200,
                step=1,
                help="Kadar kolesterol total dalam darah (mg/dl). Kadar ideal umumnya di bawah 200 mg/dl.",
            )
            fasting_bs = st.selectbox(
                "Gula Darah Puasa",
                options=list(FASTING_BS_LABELS.keys()),
                format_func=lambda x: FASTING_BS_LABELS[x],
                help="Apakah kadar gula darah setelah berpuasa lebih dari 120 mg/dl.",
            )

        with col2:
            resting_ecg = st.selectbox(
                "Hasil EKG Istirahat",
                options=list(RESTING_ECG_LABELS.keys()),
                format_func=lambda x: RESTING_ECG_LABELS[x],
                help="Hasil rekaman aktivitas listrik jantung (elektrokardiogram) saat pasien beristirahat.",
            )
            max_hr = st.number_input(
                "Detak Jantung Maksimum (bpm)",
                min_value=60,
                max_value=220,
                value=150,
                step=1,
                help="Detak jantung tertinggi (denyut per menit) yang dicapai saat uji aktivitas atau olahraga.",
            )
            exercise_angina = st.selectbox(
                "Nyeri Dada Saat Olahraga (Exercise Angina)",
                options=list(EXERCISE_ANGINA_LABELS.keys()),
                format_func=lambda x: EXERCISE_ANGINA_LABELS[x],
                help="Apakah pasien merasakan nyeri atau sesak di dada saat berolahraga/beraktivitas fisik.",
            )
            oldpeak = st.number_input(
                "Oldpeak (Depresi Segmen ST)",
                min_value=0.0,
                max_value=7.0,
                value=1.0,
                step=0.1,
                format="%.1f",
                help="Penurunan segmen ST pada grafik EKG saat olahraga dibanding istirahat (menunjukkan tingkat stres jantung).",
            )
            st_slope = st.selectbox(
                "Kemiringan Segmen ST (ST Slope)",
                options=list(ST_SLOPE_LABELS.keys()),
                format_func=lambda x: ST_SLOPE_LABELS[x],
                help="Arah kemiringan grafik segmen ST pada puncak aktivitas EKG: Upsloping (menanjak), Flat (datar), Downsloping (menurun).",
            )

        submitted = st.form_submit_button(
            "Prediksi",
            type="primary",
            width="stretch",
        )

    user_inputs: dict[str, Any] = {
        "age": age,
        "sex": sex,
        "chest pain type": chest_pain_type,
        "resting bp s": resting_bp,
        "cholesterol": cholesterol,
        "fasting blood sugar": fasting_bs,
        "resting ecg": resting_ecg,
        "max heart rate": max_hr,
        "exercise angina": exercise_angina,
        "oldpeak": oldpeak,
        "ST slope": st_slope,
    }
    return submitted, user_inputs


def render_results(
    artifact: dict[str, Any],
    user_inputs: dict[str, Any],
    result: dict[str, Any],
    load_warnings: list[str] | None = None,
) -> None:
    """Menampilkan hasil prediksi, gauge chart, ringkasan input, detail model, dan faktor risiko."""
    prob = result["probability"]
    prob_pct = prob * 100.0
    threshold = result["threshold"]
    threshold_pct = threshold * 100.0
    pred_class = result["predicted_class"]
    pred_label = result["predicted_label"]

    st.divider()
    st.subheader("Hasil Prediksi")

    if pred_class == 0:
        st.markdown(
            f"""
            <div class="result-banner-normal">
                <p class="result-banner-title">✅ Hasil Klasifikasi: {pred_label}</p>
                <p class="result-banner-sub">
                    Probabilitas risiko berada di bawah ambang batas keputusan model ({threshold_pct:.0f}%).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="result-banner-risk">
                <p class="result-banner-title">🚨 Hasil Klasifikasi: {pred_label}</p>
                <p class="result-banner-sub">
                    Probabilitas risiko mencapai atau melebihi ambang batas keputusan model ({threshold_pct:.0f}%).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col_metric, col_gauge = st.columns([1, 1.3], gap="large")

    with col_metric:
        delta_pct = prob_pct - threshold_pct
        st.metric(
            label="Probabilitas Penyakit Jantung",
            value=f"{prob_pct:.1f}%",
            delta=f"{delta_pct:+.1f}% vs threshold ({threshold_pct:.0f}%)",
            delta_color="inverse",
        )
        st.progress(min(max(prob, 0.0), 1.0), text=f"Tingkat probabilitas: {prob_pct:.1f}%")

        if prob_pct < 30:
            zone_desc = "Zona Hijau (< 30%): Probabilitas risiko rendah menurut estimasi model."
        elif prob_pct <= 60:
            zone_desc = "Zona Kuning (30%–60%): Probabilitas risiko menengah / perlu kewaspadaan."
        else:
            zone_desc = "Zona Merah (> 60%): Probabilitas risiko tinggi menurut estimasi model."
        st.caption(zone_desc)

    with col_gauge:
        fig = create_gauge_chart(prob_pct, threshold_pct)
        st.plotly_chart(fig, width="stretch")

    st.markdown("#### Ringkasan Input Pengguna")
    summary_df = build_summary_table(user_inputs)
    st.dataframe(summary_df, width="stretch", hide_index=True)

    with st.expander("Detail model", expanded=False):
        st.markdown(f"- **Nama Model:** `{artifact.get('model_name', '-')}`")
        st.markdown(f"- **Threshold Keputusan:** `{threshold:.2f}` ({threshold_pct:.0f}%)")
        if "target_column" in artifact:
            st.markdown(f"- **Kolom Target:** `{artifact['target_column']}`")
        if "training_note" in artifact:
            st.markdown(f"- **Catatan Pelatihan:** {artifact['training_note']}")

        base_models = result.get("base_models", [])
        if base_models:
            st.markdown("**Probabilitas Tiap Model Dasar (`model.named_estimators_`):**")
            bm_cols = st.columns(len(base_models))
            for col_obj, bm in zip(bm_cols, base_models):
                with col_obj:
                    st.metric(
                        label=bm["name"],
                        value=f"{bm['probability'] * 100:.1f}%",
                        delta=bm["predicted_label"],
                        delta_color="normal" if bm["predicted_class"] == 0 else "inverse",
                    )

            votes = [bm["predicted_class"] for bm in base_models]
            if len(set(votes)) == 1:
                agreed_label = base_models[0]["predicted_label"]
                st.success(
                    f"Ketiga model dasar sepakat memprediksi **{agreed_label}** pada threshold {threshold:.2f}."
                )
            else:
                risk_count = sum(votes)
                normal_count = len(votes) - risk_count
                st.info(
                    f"Model dasar belum sepenuhnya sepakat: {risk_count} model memprediksi "
                    f"Penyakit Jantung dan {normal_count} model memprediksi Normal (keputusan akhir diambil dari rata-rata probabilitas Soft Voting)."
                )

        if load_warnings:
            st.caption(
                "Catatan kompatibilitas versi library saat memuat model:\n\n"
                + "\n".join(f"- {w}" for w in load_warnings[:5])
            )

    with st.expander("Faktor risiko dari input", expanded=False):
        st.warning(
            "**Label Penting:** Peringatan di bawah ini berasal dari **aturan umum kesehatan (rule-based)** "
            "berdasarkan nilai input Anda, **BUKAN penjelasan, kontribusi fitur, atau interpretasi internal model machine learning**."
        )
        findings = get_rule_based_risk_factors(user_inputs)
        if not findings:
            st.success(
                "Berdasarkan aturan skrining umum sederhana, tidak ada parameter input yang melewati ambang batas risiko tinggi. "
                "Tetap jaga pola hidup sehat dan lakukan pemeriksaan rutin."
            )
        else:
            for level, message in findings:
                if level == "warning":
                    st.warning(message)
                else:
                    st.info(message)

    render_disclaimer("Disclaimer Medis")


def main() -> None:
    """Titik masuk utama aplikasi Streamlit."""
    inject_custom_css()

    st.markdown(
        """
        <div class="main-header">
            <h1>❤️ Prediksi Risiko Penyakit Jantung</h1>
            <p>Aplikasi skrining awal menggunakan model terlatih (Soft Voting + Random Oversampling)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_disclaimer("Penting — Baca Sebelum Menggunakan")

    if MISSING_IMPORT_ERROR:
        st.error(
            f"Library yang dibutuhkan belum terpasang ({MISSING_IMPORT_ERROR}). "
            "Pastikan file `requirements.txt` sudah di-commit dan di-push ke GitHub, "
            "lalu jalankan `pip install -r requirements.txt` (atau klik Reboot app di Streamlit Cloud)."
        )
        st.stop()

    try:
        artifact, load_warnings = load_model(MODEL_PATH)
    except FileNotFoundError as exc:
        st.error(f"Gagal memuat model: {exc}")
        st.stop()
    except (ModuleNotFoundError, ImportError) as exc:
        st.error(
            "Gagal memuat model karena library yang dibutuhkan tidak tersedia atau tidak cocok "
            f"({exc}). Pastikan dependencies pada requirements.txt sudah terpasang "
            f"(scikit-learn=={sklearn.__version__}, xgboost=={xgboost.__version__}, imbalanced-learn)."
        )
        st.stop()
    except Exception as exc:
        st.error(
            "Terjadi kesalahan saat memuat atau memvalidasi file model "
            f"(`{MODEL_PATH.name}`): {exc}. "
            "Kemungkinan penyebabnya adalah versi scikit-learn/xgboost/joblib yang tidak kompatibel atau file model rusak."
        )
        st.stop()

    submitted, user_inputs = render_input_form()

    if submitted:
        validation_errors = validate_inputs(user_inputs)
        if validation_errors:
            st.error(
                "Input tidak valid:\n\n" + "\n".join(f"- {err}" for err in validation_errors)
            )
            st.stop()

        try:
            input_df = build_input_df(user_inputs, list(artifact["feature_names"]))
            result = predict(artifact, input_df)
        except Exception as exc:
            st.error(
                f"Gagal menjalankan prediksi dengan model: {exc}. "
                "Periksa kesesuaian format input dan versi library machine learning."
            )
            st.stop()

        st.session_state["last_inputs"] = user_inputs
        st.session_state["last_result"] = result

    if "last_result" in st.session_state and "last_inputs" in st.session_state:
        render_results(
            artifact=artifact,
            user_inputs=st.session_state["last_inputs"],
            result=st.session_state["last_result"],
            load_warnings=load_warnings,
        )


if __name__ == "__main__":
    main()
