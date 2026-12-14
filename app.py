import json
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from datetime import date

st.set_page_config(
    page_title="Bike Sharing Demand Prediction System",
    page_icon="🚲",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_CANDIDATES = [
    "best_bike_sharing_model.pth",
    "best_bike_sharing_model.joblib",
    "best_bike_sharing_model.pkl",
]
METRICS_PATH = os.path.join(BASE_DIR, "model_metrics.json")

DEFAULT_METRICS = [
    {
        "Model": "Linear Regression (Tuned)",
        "Train_MAE": 62.7389,
        "Test_MAE": 98.3663,
        "Train_RMSE": 89.0341,
        "Test_RMSE": 131.1901,
        "Train_R2": 0.7138,
        "Test_R2": 0.6365,
        "Gap_R2": 0.0773,
        "Status_Fit": "Good Fit",
    },
    {
        "Model": "Random Forest Regressor (Tuned)",
        "Train_MAE": 11.5727,
        "Test_MAE": 48.2571,
        "Train_RMSE": 19.3690,
        "Test_RMSE": 74.9678,
        "Train_R2": 0.9865,
        "Test_R2": 0.8813,
        "Gap_R2": 0.1052,
        "Status_Fit": "Overfit",
    },
]


@st.cache_resource
def load_model():
    for filename in MODEL_CANDIDATES:
        path = os.path.join(BASE_DIR, filename)
        if os.path.exists(path):
            try:
                return joblib.load(path), filename, None
            except Exception as exc:
                return None, filename, str(exc)
    return None, None, None


@st.cache_data
def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data
    return {
        "best_model": "Random Forest Regressor",
        "windspeed_median_imputation": 12.9980,
        "evaluation": DEFAULT_METRICS,
    }


model, model_filename, model_error = load_model()
metrics_data = load_metrics()
wind_median = metrics_data.get("windspeed_median_imputation", 12.9980)

# --- Sidebar Navigation ---
st.sidebar.title("🚲 Navigasi Aplikasi")
page = st.sidebar.radio(
    "Pilih Halaman:",
    ["Dashboard", "Prediksi Penyewaan", "Evaluasi Model"],
)

st.sidebar.markdown("---")
if model is not None:
    st.sidebar.success(f"Model aktif: `{model_filename}`")
elif model_error is not None:
    st.sidebar.error(
        f"Gagal memuat `{model_filename}` karena perbedaan versi scikit-learn/Python. "
        "Samakan versi `scikit-learn` di `requirements.txt` dengan Google Colab."
    )
else:
    st.sidebar.warning(
        "File model belum ditemukan. Letakkan `best_bike_sharing_model.pth` "
        "(atau `.joblib`) di folder yang sama dengan `app.py`."
    )

# --- Page 1: Dashboard ---
if page == "Dashboard":
    st.title("Bike Sharing Demand Prediction System")
    st.subheader(
        "Sistem Prediksi Permintaan Penyewaan Sepeda Berdasarkan Waktu dan Kondisi Cuaca"
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Dataset", "Capital Bikeshare", "2011–2012 (Kaggle)")
    col2.metric("Algoritma Terbaik", metrics_data.get("best_model", "Random Forest"), "Test R² = 0.8813")
    col3.metric("Target Prediksi", "count", "Jumlah sewa / jam")

    st.markdown("### Ringkasan Proyek (CRISP-DM)")
    st.write(
        """
        Aplikasi ini dibangun untuk membantu pengelola layanan penyewaan sepeda dalam
        memperkirakan jumlah permintaan penyewaan per jam berdasarkan informasi waktu,
        kalender, dan kondisi cuaca sehingga perencanaan operasional dan distribusi
        sepeda dapat dilakukan secara lebih tepat.
        """
    )

    st.markdown("### Fitur Utama Aplikasi")
    st.markdown(
        """
        - **Dashboard**: Gambaran umum proyek, sumber data, dan status model aktif.
        - **Prediksi Penyewaan**: Formulir input tanggal, jam, kalender, dan cuaca untuk menghasilkan estimasi penyewaan per jam.
        - **Evaluasi Model**: Perbandingan metrik **MAE**, **RMSE**, dan **R²** antara **Linear Regression** dan **Random Forest Regressor**.
        """
    )

# --- Page 2: Prediksi Penyewaan ---
elif page == "Prediksi Penyewaan":
    st.title("Prediksi Permintaan Penyewaan Sepeda")
    st.write("Masukkan informasi waktu, kalender, dan kondisi cuaca untuk mendapatkan estimasi jumlah penyewaan dalam satu jam.")

    with st.form("prediction_form"):
        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown("#### 1. Informasi Waktu & Kalender")
            selected_date = st.date_input("Tanggal", value=date(2012, 6, 15))
            hour = st.slider("Jam (0 - 23)", min_value=0, max_value=23, value=17)

            season_options = {
                "1 - Spring (Semi)": 1,
                "2 - Summer (Panas)": 2,
                "3 - Fall (Gugur)": 3,
                "4 - Winter (Dingin)": 4,
            }
            season_label = st.selectbox("Musim (Season)", list(season_options.keys()), index=1)
            season = season_options[season_label]

            holiday = st.selectbox(
                "Hari Libur Nasional (Holiday)",
                options=[0, 1],
                format_func=lambda x: "0 - Bukan Hari Libur" if x == 0 else "1 - Hari Libur",
            )
            workingday = st.selectbox(
                "Hari Kerja (Workingday)",
                options=[0, 1],
                index=1,
                format_func=lambda x: "0 - Akhir Pekan / Libur" if x == 0 else "1 - Hari Kerja",
            )

        with col_right:
            st.markdown("#### 2. Kondisi Cuaca")
            weather_options = {
                "1 - Cerah / Sedikit Berawan": 1,
                "2 - Berkabut / Berawan": 2,
                "3 - Hujan Ringan / Salju Ringan": 3,
                "4 - Hujan Lebat / Cuaca Ekstrem": 4,
            }
            weather_label = st.selectbox("Kondisi Cuaca (Weather)", list(weather_options.keys()), index=0)
            weather = weather_options[weather_label]

            temp = st.number_input("Suhu Udara (°C)", min_value=-10.0, max_value=45.0, value=26.0, step=0.5)
            atemp = st.number_input("Suhu Terasa / Feels Like (°C)", min_value=-10.0, max_value=50.0, value=30.0, step=0.5)
            humidity = st.slider("Kelembapan (%)", min_value=0, max_value=100, value=55)
            windspeed = st.number_input("Kecepatan Angin", min_value=0.0, max_value=60.0, value=12.0, step=0.5)

        submitted = st.form_submit_button("Prediksi Permintaan Sepeda", type="primary")

    if submitted:
        if model is None:
            st.error(
                "Model belum bisa digunakan! Periksa pesan status model di sidebar sebelah kiri."
            )
        else:
            effective_windspeed = wind_median if windspeed == 0 else windspeed
            input_df = pd.DataFrame(
                [
                    {
                        "season": season,
                        "holiday": holiday,
                        "workingday": workingday,
                        "weather": weather,
                        "temp": float(temp),
                        "atemp": float(atemp),
                        "humidity": int(humidity),
                        "windspeed": float(effective_windspeed),
                        "year": selected_date.year,
                        "month": selected_date.month,
                        "day": selected_date.day,
                        "dayofweek": selected_date.weekday(),
                        "hour": int(hour),
                    }
                ]
            )

            raw_pred = model.predict(input_df)[0]
            predicted_count = int(round(max(0.0, float(raw_pred))))

            st.markdown("---")
            st.subheader("Hasil Prediksi")
            res_col1, res_col2 = st.columns(2)
            res_col1.metric("Estimasi Penyewaan Sepeda", f"{predicted_count} sepeda / jam")

            if predicted_count < 100:
                kategori = "Permintaan Rendah"
                saran = "Kebutuhan distribusi minimal; cocok untuk jadwal pemeliharaan sepeda."
            elif predicted_count < 250:
                kategori = "Permintaan Sedang"
                saran = "Siapkan stok sepeda standar di stasiun utama."
            else:
                kategori = "Permintaan Tinggi"
                saran = "Prioritaskan penambahan stok sepeda dan pantau ketersediaan di titik ramai."

            res_col2.metric("Kategori Permintaan", kategori)
            st.info(f"**Rekomendasi Operasional:** {saran}")

            with st.expander("Lihat Detail Input yang Diproses Model"):
                st.dataframe(input_df, use_container_width=True)

# --- Page 3: Evaluasi Model ---
elif page == "Evaluasi Model":
    st.title("Evaluasi & Perbandingan Model")
    st.write(
        "Perbandingan performa algoritma **Linear Regression (Tuned)** dan "
        "**Random Forest Regressor (Tuned)** menggunakan metrik **MAE**, **RMSE**, dan **R²**."
    )

    eval_records = metrics_data.get("evaluation", DEFAULT_METRICS)
    eval_df = pd.DataFrame(eval_records)
    st.dataframe(eval_df, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Perbandingan Test RMSE (Lebih Rendah Lebih Baik)")
        st.bar_chart(eval_df.set_index("Model")[["Train_RMSE", "Test_RMSE"]])
    with col2:
        st.markdown("#### Perbandingan Test R² (Lebih Tinggi Lebih Baik)")
        st.bar_chart(eval_df.set_index("Model")[["Train_R2", "Test_R2"]])

    st.markdown("### Ringkasan Analisis")
    st.markdown(
        """
        - **Linear Regression (Tuned)** memiliki selisih performa *training* dan *testing* yang kecil (**Gap R² = 0.0773**, status **Good Fit**), namun kapasitasnya terbatas pada hubungan linear (**Test R² = 0.6365**, **Test RMSE = 131.19**).
        - **Random Forest Regressor (Tuned)** memberikan akurasi prediksi jauh lebih tinggi pada data uji (**Test MAE = 48.26**, **Test RMSE = 74.97**, **Test R² = 0.8813**), sehingga dipilih sebagai model utama untuk prediksi aplikasi.
        """
    )