import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(
    page_title="Prediksi Penyakit Jantung",
    page_icon="❤️",
    layout="wide"
)

st.title("❤️ Aplikasi Prediksi Penyakit Jantung")
st.write(
    "Aplikasi ini menggunakan dataset Heart Disease untuk melatih model "
    "Machine Learning dan memperkirakan kemungkinan adanya penyakit jantung "
    "berdasarkan atribut yang dimasukkan."
)

FEATURES = [
    "age", "sex", "chest pain type", "resting bp s", "cholesterol",
    "fasting blood sugar", "resting ecg", "max heart rate",
    "exercise angina", "oldpeak", "ST slope"
]
TARGET = "target"

# Keterangan kode kategori pada dataset
CATEGORY_INFO = {
    "sex": {
        0: "Perempuan (0)",
        1: "Laki-laki (1)"
    },
    "chest pain type": {
        1: "Typical angina",
        2: "Atypical angina",
        3: "Non-anginal pain",
        4: "Asymptomatic"
    },
    "fasting blood sugar": {
        0: "≤ 120 mg/dl",
        1: "> 120 mg/dl"
    },
    "resting ecg": {
        0: "Normal",
        1: "ST-T wave abnormality",
        2: "Left ventricular hypertrophy"
    },
    "exercise angina": {
        0: "0",
        1: "1"
    },
    "ST slope": {
        1: "Upsloping",
        2: "Flat",
        3: "Downsloping"
    }
}

@st.cache_data
def load_data(uploaded_file):
    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
    else:
        data = pd.read_csv("heart_disease_soft_voting_oversampling.joblib")

    data.columns = data.columns.str.strip()
    missing = [col for col in FEATURES + [TARGET] if col not in data.columns]
    if missing:
        raise ValueError(f"Kolom berikut tidak ditemukan dalam dataset: {missing}")

    data = data[FEATURES + [TARGET]].copy()
    data = data.dropna()
    data[TARGET] = data[TARGET].astype(int)
    return data

@st.cache_resource
def train_model(data):
    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions)

    return model, accuracy, matrix, y_test, predictions

with st.sidebar:
    st.header("Sumber Dataset")
    uploaded_file = st.file_uploader(
        "Unggah file CSV",
        type=["csv"],
        help="Jika tidak mengunggah file, aplikasi akan membaca CSV yang berada satu folder dengan app.py."
    )

try:
    data = load_data(uploaded_file)
except FileNotFoundError:
    st.error(
        "Dataset tidak ditemukan. Letakkan file "
        "'heart_statlog_cleveland_hungary_final(2).csv' satu folder dengan app.py "
        "atau unggah file CSV melalui sidebar."
    )
    st.stop()
except Exception as error:
    st.error(f"Gagal membaca dataset: {error}")
    st.stop()

if not set(data[TARGET].unique()).issubset({0, 1}):
    st.error("Kolom target harus berisi label 0 dan 1.")
    st.stop()

try:
    model, accuracy, matrix, y_test, predictions = train_model(data)
except Exception as error:
    st.error(f"Model gagal dilatih: {error}")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Ringkasan Dataset", "Evaluasi Model", "Prediksi"])

with tab1:
    st.subheader("Informasi Dataset")
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah Data", f"{len(data):,}")
    c2.metric("Jumlah Fitur", len(FEATURES))
    c3.metric("Akurasi Model", f"{accuracy * 100:.2f}%")

    st.write("Contoh data:")
    st.dataframe(data.head(10), use_container_width=True)

    st.write("Distribusi target")
    target_counts = data[TARGET].value_counts().sort_index()
    chart_data = pd.DataFrame({
        "Kategori": ["Tidak terindikasi (0)", "Terindikasi (1)"],
        "Jumlah": [
            int(target_counts.get(0, 0)),
            int(target_counts.get(1, 0))
        ]
    })
    st.bar_chart(chart_data.set_index("Kategori"))

    st.caption(
        "Label target: 0 = tidak terindikasi penyakit jantung pada dataset, "
        "1 = terindikasi penyakit jantung pada dataset."
    )

with tab2:
    st.subheader("Evaluasi Random Forest")
    st.metric("Accuracy", f"{accuracy * 100:.2f}%")

    st.write("Confusion Matrix")
    cm_df = pd.DataFrame(
        matrix,
        index=["Aktual 0", "Aktual 1"],
        columns=["Prediksi 0", "Prediksi 1"]
    )
    st.dataframe(cm_df, use_container_width=True)

    st.write("Classification Report")
    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Tidak terindikasi (0)", "Terindikasi (1)"],
        output_dict=True,
        zero_division=0
    )
    st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)

    importance = pd.DataFrame({
        "Fitur": FEATURES,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)

    st.write("Feature Importance")
    st.bar_chart(importance.set_index("Fitur"))

with tab3:
    st.subheader("Masukkan Data untuk Prediksi")
    st.info(
        "Masukkan nilai sesuai satuan dan kategori yang tersedia. "
        "Hasil merupakan prediksi model dari dataset, bukan diagnosis medis."
    )

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Usia (tahun)", min_value=1, max_value=120, value=45)
            sex = st.selectbox(
                "Jenis kelamin",
                options=[1, 0],
                format_func=lambda x: CATEGORY_INFO["sex"][x]
            )
            chest_pain = st.selectbox(
                "Tipe nyeri dada",
                options=[1, 2, 3, 4],
                format_func=lambda x: f"{x} - {CATEGORY_INFO['chest pain type'][x]}"
            )
            resting_bp = st.number_input(
                "Tekanan darah istirahat (mm Hg)",
                min_value=50, max_value=250, value=120
            )
            cholesterol = st.number_input(
                "Kolesterol (mg/dl)",
                min_value=0, max_value=700, value=200
            )
            fasting_bs = st.selectbox(
                "Gula darah puasa",
                options=[0, 1],
                format_func=lambda x: CATEGORY_INFO["fasting blood sugar"][x]
            )

        with col2:
            resting_ecg = st.selectbox(
                "Hasil ECG istirahat",
                options=[0, 1, 2],
                format_func=lambda x: f"{x} - {CATEGORY_INFO['resting ecg'][x]}"
            )
            max_hr = st.number_input(
                "Denyut jantung maksimum",
                min_value=50, max_value=250, value=150
            )
            exercise_angina = st.selectbox(
                "Angina akibat olahraga",
                options=[0, 1],
                format_func=lambda x: CATEGORY_INFO["exercise angina"][x]
            )
            oldpeak = st.number_input(
                "Oldpeak",
                min_value=-5.0, max_value=10.0, value=0.0, step=0.1
            )
            st_slope = st.selectbox(
                "Kemiringan segmen ST",
                options=[1, 2, 3],
                format_func=lambda x: f"{x} - {CATEGORY_INFO['ST slope'][x]}"
            )

        submitted = st.form_submit_button("Proses Prediksi")

    if submitted:
        input_data = pd.DataFrame([{
            "age": age,
            "sex": sex,
            "chest pain type": chest_pain,
            "resting bp s": resting_bp,
            "cholesterol": cholesterol,
            "fasting blood sugar": fasting_bs,
            "resting ecg": resting_ecg,
            "max heart rate": max_hr,
            "exercise angina": exercise_angina,
            "oldpeak": oldpeak,
            "ST slope": st_slope
        }], columns=FEATURES)

        probabilities = model.predict_proba(input_data)[0]
        positive_probability = float(
        probabilities[list(model.classes_).index(1)]
        )

        THRESHOLD = 0.25

        # Menentukan hasil prediksi berdasarkan threshold
        result = 1 if positive_probability >= THRESHOLD else 0

        st.divider()
        if result == 1:
            st.error("Hasil model: Terindikasi penyakit jantung (kelas 1)")
        else:
            st.success("Hasil model: Tidak terindikasi penyakit jantung (kelas 0)")

        st.metric(
            "Probabilitas prediksi kelas 1",
            f"{positive_probability * 100:.2f}%"
        )
        st.caption(
            "Probabilitas ini adalah keluaran model, bukan persentase risiko klinis. "
            "Jangan gunakan aplikasi ini untuk menentukan diagnosis atau pengobatan. "
            "Konsultasikan kondisi kesehatan dengan tenaga medis."
        )

st.divider()
st.caption(
    "Catatan: Model dilatih dari dataset yang digunakan pada aplikasi ini. "
    "Performa pada data lain dapat berbeda."
)
