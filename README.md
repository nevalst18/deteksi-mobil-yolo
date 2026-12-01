# Deteksi dan Penghitungan Mobil (YOLOv8 + Streamlit)

## Langkah
1. Training di Google Colab memakai `train_colab.py` -> hasilkan `best.pt`.
2. Taruh `best.pt` di folder yang sama dengan `app.py`.
3. Install dan jalankan:
   ```
   pip install -r requirements.txt
   streamlit run app.py
   ```

Tanpa `best.pt`, aplikasi tetap jalan memakai model YOLOv8n bawaan (demo saja).

## Deploy
Upload ke GitHub (termasuk `best.pt`, biasanya < 10 MB untuk YOLOv8n),
lalu deploy di https://streamlit.io/cloud.
