"""Deteksi dan Penghitungan Mobil dengan YOLOv8 (Streamlit).

Model dilatih pada dataset CarDetectionYolov8 (5 kelas).
Kelas 0 = mobil (angka utama). Nama kelas lain ISI SESUAI hasil pengecekan
dataset di CLASS_NAMES di bawah.
"""
import os
from collections import Counter

import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

MODEL_PATH = "best.pt"        # hasil training kalian
FALLBACK_MODEL = "yolov8n.pt"  # model COCO bawaan (demo sementara)
COCO_CAR_CLASS = 2

# Ganti nama kelas 1, 2, 4 setelah kalian pastikan artinya dari dataset.
CAR_CLASS_ID = 0
CLASS_NAMES = {
    0: "mobil",
    1: "sepeda motor",
    2: "truk",
    3: "bus",
    4: "sepeda",
}

st.set_page_config(page_title="Deteksi Mobil YOLOv8", page_icon="🚗", layout="wide")


@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        m = YOLO(MODEL_PATH)
        m.model.names = CLASS_NAMES  # tampilkan nama kelas, bukan angka
        return m, True
    return YOLO(FALLBACK_MODEL), False


model, is_custom = load_model()

st.title("🚗 Deteksi dan Penghitungan Jumlah Mobil")
st.caption("Algoritma YOLOv8 · Pengolahan Citra Digital")

if not is_custom:
    st.warning(
        "File `best.pt` tidak ditemukan. Aplikasi memakai model YOLOv8n bawaan "
        "(COCO, kelas 'car') hanya untuk demo. Letakkan `best.pt` hasil training "
        "di folder yang sama dengan app.py."
    )

with st.sidebar:
    st.header("Pengaturan")
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.50, 0.05)
    iou = st.slider("IoU threshold (NMS)", 0.1, 0.9, 0.45, 0.05)
    only_car = st.checkbox("Tampilkan hanya mobil", value=True)

file = st.file_uploader("Upload citra (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])

if file:
    img = Image.open(file).convert("RGB")

    if is_custom:
        classes = [CAR_CLASS_ID] if only_car else None
    else:
        classes = [COCO_CAR_CLASS]

    with st.spinner("Mendeteksi..."):
        result = model.predict(np.array(img), conf=conf, iou=iou, classes=classes, verbose=False)[0]

    annotated = result.plot()[:, :, ::-1]  # BGR -> RGB
    ids = [int(c) for c in result.boxes.cls.cpu().numpy()]
    per_class = Counter(ids)

    col1, col2 = st.columns(2)
    col1.subheader("Citra asli")
    col1.image(img, use_container_width=True)
    col2.subheader("Hasil deteksi")
    col2.image(annotated, use_container_width=True)

    car_total = len(ids) if not is_custom else per_class.get(CAR_CLASS_ID, 0)
    st.metric("Jumlah mobil terdeteksi", car_total)

    if is_custom and not only_car and per_class:
        st.write("Rincian per kelas:")
        st.table({
            "Kelas": [CLASS_NAMES.get(k, str(k)) for k in sorted(per_class)],
            "Jumlah": [per_class[k] for k in sorted(per_class)],
        })

    if len(ids):
        confs = result.boxes.conf.cpu().numpy()
        st.write(f"Rata-rata confidence: **{confs.mean():.2f}** "
                 f"(min {confs.min():.2f}, maks {confs.max():.2f})")
else:
    st.info("Silakan upload citra untuk memulai.")
