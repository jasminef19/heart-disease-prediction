## IMPORT LIBRARY DAN LOAD MODEL
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

# Konfigurasi halaman
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# Lokasi file model
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "heart_disease_model.pkl"

# Memuat model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()


## SIDEBAR DAN NAVIGASI
# Sidebar
with st.sidebar:
    st.title("❤️ Heart Disease")
    st.caption("Machine Learning Capstone Project")

    st.divider()

    page = st.radio(
        "Navigasi",
        ["Prediksi", "Performa Model", "Tentang Proyek"]
    )

    st.divider()

    st.markdown("**Model:** Logistic Regression + PCA")
    st.markdown("**Dataset:** UCI Heart Disease")
    st.markdown("**Developed by:** Jasmine Fathina Hakim")


## HALAMAN PREDIKSI
if page == "Prediksi":

    st.title("❤️ Heart Disease Prediction")

    st.write(
        "Aplikasi klasifikasi penyakit jantung menggunakan "
        "Logistic Regression dan Principal Component Analysis (PCA)."
    )

    # Ringkasan performa model
    m1, m2, m3 = st.columns(3)

    m1.metric("Test Accuracy", "88.52%")
    m2.metric("Test Recall", "92.86%")
    m3.metric("Test ROC-AUC", "0.9556")

    st.divider()

    st.subheader("Informasi Pasien")

    with st.form("prediction_form"):

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("#### Informasi Umum")

            age = st.number_input(
                "Usia (tahun)",
                min_value=29,
                max_value=77,
                value=54
            )

            sex = st.selectbox(
                "Jenis Kelamin",
                options=[0, 1],
                format_func=lambda x: {
                    0: "Perempuan",
                    1: "Laki-laki"
                }[x]
            )

            cp = st.selectbox(
                "Tipe Nyeri Dada",
                options=[1, 2, 3, 4],
                format_func=lambda x: {
                    1: "Typical Angina",
                    2: "Atypical Angina",
                    3: "Non-anginal Pain",
                    4: "Asymptomatic"
                }[x]
            )

            trestbps = st.number_input(
                "Tekanan Darah Istirahat (mmHg)",
                min_value=94,
                max_value=200,
                value=130
            )

            chol = st.number_input(
                "Kolesterol (mg/dL)",
                min_value=126,
                max_value=564,
                value=240
            )

        with col2:
            st.markdown("#### Pemeriksaan Jantung")

            fbs = st.selectbox(
                "Gula Darah Puasa > 120 mg/dL",
                options=[0, 1],
                format_func=lambda x: {
                    0: "Tidak",
                    1: "Ya"
                }[x]
            )

            restecg = st.selectbox(
                "Hasil ECG Istirahat",
                options=[0, 1, 2],
                format_func=lambda x: {
                    0: "Normal",
                    1: "ST-T Abnormality",
                    2: "LV Hypertrophy"
                }[x]
            )

            thalach = st.number_input(
                "Detak Jantung Maksimum (bpm)",
                min_value=71,
                max_value=202,
                value=150
            )

            exang = st.selectbox(
                "Angina Akibat Aktivitas Fisik",
                options=[0, 1],
                format_func=lambda x: {
                    0: "Tidak",
                    1: "Ya"
                }[x]
            )

        with col3:
            st.markdown("#### Pemeriksaan Lanjutan")

            oldpeak = st.number_input(
                "ST Depression (Oldpeak)",
                min_value=0.0,
                max_value=6.2,
                value=1.0,
                step=0.1
            )

            slope = st.selectbox(
                "Kemiringan Segmen ST",
                options=[1, 2, 3],
                format_func=lambda x: {
                    1: "Upsloping",
                    2: "Flat",
                    3: "Downsloping"
                }[x]
            )

            ca = st.selectbox(
                "Jumlah Pembuluh Darah Utama",
                options=[0, 1, 2, 3, None],
                format_func=lambda x: (
                    "Tidak diketahui" if x is None else str(x)
                )
            )

            thal = st.selectbox(
                "Hasil Thallium Test",
                options=[3, 6, 7, None],
                format_func=lambda x: {
                    3: "Normal",
                    6: "Fixed Defect",
                    7: "Reversible Defect",
                    None: "Tidak diketahui"
                }[x]
            )

        submitted = st.form_submit_button(
            "Jalankan Prediksi",
            type="primary",
            use_container_width=True
        )

## MENAMPILKAN HASIL PREDIKSI
    if submitted:

        # Membentuk DataFrame input
        input_data = pd.DataFrame([{
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": np.nan if ca is None else ca,
            "thal": np.nan if thal is None else thal
        }])

        # Menyesuaikan urutan fitur
        input_data = input_data[model.feature_names_in_]

        # Prediksi
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0]

        st.divider()
        st.subheader("Hasil Prediksi Model")

        if prediction == 1:
            st.warning(
                "Model memprediksi kelas positif penyakit jantung."
            )
        else:
            st.info(
                "Model memprediksi kelas negatif penyakit jantung."
            )

        col1, col2 = st.columns(2)

        col1.metric(
            "Probabilitas Kelas Negatif",
            f"{probability[0] * 100:.2f}%"
        )

        col2.metric(
            "Probabilitas Kelas Positif",
            f"{probability[1] * 100:.2f}%"
        )

        st.progress(float(probability[1]))

        with st.expander("Lihat Data Input"):
            st.dataframe(input_data)

        st.caption(
            "Probabilitas merupakan estimasi model, bukan "
            "probabilitas klinis yang telah tervalidasi."
        )

    st.divider()

    st.info(
        "Disclaimer: Aplikasi ini dikembangkan untuk tujuan "
        "edukasi dan demonstrasi machine learning, bukan "
        "sebagai alat diagnosis atau pengganti pemeriksaan medis."
    )
    

## HALAMAN PERFORMA MODEL
elif page == "Performa Model":

    st.title("📊 Performa Model")

    st.write(
        "Hasil evaluasi Logistic Regression dengan PCA "
        "menggunakan 61 data testing."
    )

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Accuracy", "88.52%")
    col2.metric("Precision", "83.87%")
    col3.metric("Recall", "92.86%")
    col4.metric("F1-score", "88.14%")
    col5.metric("ROC-AUC", "0.9556")

    st.divider()

    st.subheader("Perbandingan Validation dan Testing")

    evaluation = pd.DataFrame({
        "Validation (CV)": [
            0.8428, 0.8614, 0.7921, 0.8220, 0.9101
        ],
        "Testing": [
            0.8852, 0.8387, 0.9286, 0.8814, 0.9556
        ]
    }, index=[
        "Accuracy", "Precision", "Recall",
        "F1-score", "ROC-AUC"
    ])

    st.bar_chart(evaluation)
    st.dataframe(evaluation)

    st.subheader("Confusion Matrix")

    confusion = pd.DataFrame(
        [[28, 5], [2, 26]],
        index=["Aktual Negatif", "Aktual Positif"],
        columns=["Prediksi Negatif", "Prediksi Positif"]
    )

    st.dataframe(confusion)

    st.write(
        "Model berhasil mengklasifikasikan 54 dari 61 "
        "observasi dengan benar, dengan 5 false positive "
        "dan 2 false negative."
    )

    st.subheader("Konfigurasi Model")

    st.table(pd.DataFrame({
        "Parameter": [
            "Algoritma", "C", "Penalty", "Solver",
            "PCA Variance", "Komponen PCA"
        ],
        "Nilai": [
            "Logistic Regression", "1", "L2",
            "liblinear", "95%", "12"
        ]
    }))


## HALAMAN TENTANG PROYEK
elif page == "Tentang Proyek":

    st.title("📖 Tentang Proyek")

    st.markdown("""
    ## Heart Disease Prediction

    Proyek ini merupakan capstone project bootcamp
    Machine Learning yang bertujuan membangun model
    klasifikasi penyakit jantung berdasarkan data klinis.

    ### Dataset

    - Sumber: UCI Machine Learning Repository
    - Dataset: Cleveland Heart Disease
    - Jumlah observasi: 303
    - Jumlah fitur asli: 13
    - Training set: 242 observasi
    - Testing set: 61 observasi

    ### Metodologi

    1. Data Preparation dan Data Cleaning
    2. Exploratory Data Analysis (EDA)
    3. Feature Engineering dan Preprocessing
    4. Principal Component Analysis (PCA)
    5. Model Selection
    6. Hyperparameter Tuning
    7. Model Evaluation
    8. Deployment menggunakan Streamlit

    ### Model Terbaik

    Logistic Regression dengan PCA menghasilkan
    accuracy sebesar 88,52% dan ROC-AUC sebesar
    0,9556 pada data testing.

    ### Keterbatasan

    - Jumlah dataset relatif kecil.
    - Belum dilakukan validasi eksternal.
    - Model belum tervalidasi untuk penggunaan klinis.
    - Aplikasi tidak menggantikan diagnosis medis.

    ### Developer

    Jasmine Fathina Hakim

    Information Systems Student —
    Institut Teknologi Sepuluh Nopember
    """)

    st.link_button(
        "Sumber Dataset UCI",
        "https://archive.ics.uci.edu/dataset/45/heart+disease"
    )