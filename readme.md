# Bike Sharing Demand Prediction System

Aplikasi web berbasis **Streamlit** untuk memprediksi jumlah permintaan penyewaan sepeda per jam berdasarkan waktu, kalender, dan kondisi cuaca menggunakan model Machine Learning (**Linear Regression** dan **Random Forest Regressor**).

## Struktur File
- `app.py` — Antarmuka aplikasi web Streamlit (Dashboard, Prediksi Penyewaan, Evaluasi Model).
- `best_bike_sharing_model.pth` — Model hasil pelatihan dari Google Colab.
- `model_metrics.json` — Ringkasan metrik evaluasi model (opsional).
- `requirements.txt` — Daftar library Python yang dibutuhkan.

## Cara Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```
