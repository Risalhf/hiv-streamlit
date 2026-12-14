# Prediksi Potensi Risiko HIV (Streamlit)

Aplikasi form prediksi berbasis LightGBM, CatBoost, dan XGBoost dari evaluasi 4 skenario.
Prototipe penelitian, bukan alat diagnosis medis.

## Langkah menyiapkan repo
1. Jalankan notebook `Evaluasi_4_Skenario_HIV.ipynb` sampai bagian 10 (Simpan Model untuk Aplikasi Streamlit).
   Sel itu membuat folder `hiv-streamlit/` berisi `models/`, `data/`, dan `requirements.txt` berisi versi persis.
2. Letakkan `app.py`, `.gitignore`, dan `README.md` ini di folder `hiv-streamlit/` tersebut
   (pakai `requirements.txt` dari notebook, bukan cadangan di sini).
3. Cek ukuran file model. GitHub menolak file di atas 100 MB.
4. Uji lokal: `pip install -r requirements.txt` lalu `streamlit run app.py`.
5. Push ke GitHub, lalu deploy lewat share.streamlit.io dengan file utama `app.py`.
   Pilih versi Python yang sama dengan yang tercetak di notebook (Advanced settings).

## Struktur
```
hiv-streamlit/
  app.py
  requirements.txt
  .gitignore
  README.md
  models/   (*.joblib dan meta.json)
  data/     (metrik_utama.csv)
```
