"""Training YOLOv8n di Google Colab (Runtime > Change runtime type > GPU T4).

Jalankan sel demi sel (salin per bagian ke Colab).
"""

# --- Sel 1: instalasi ---
# !pip install ultralytics roboflow

# --- Sel 2: download dataset dari Roboflow (format YOLOv8) ---
# Buka halaman dataset > Download Dataset > YOLOv8 > "show download code",
# lalu salin api_key / workspace / project / version dari sana.
# from roboflow import Roboflow
# rf = Roboflow(api_key="API_KEY_KALIAN")
# project = rf.workspace("vehicle-counting").project("vehicle-detection-3mmwj")
# dataset = project.version(1).download("yolov8")   # cek nomor versi di Roboflow

# --- Sel 3: training ---
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.train(
    data="DATASET_FOLDER/data.yaml",  # ganti dengan path dataset hasil download
    epochs=100,
    batch=16,
    imgsz=640,
    lr0=0.01,
    cos_lr=True,
    optimizer="SGD",
    momentum=0.937,
    weight_decay=0.0005,
    project="runs",
    name="mobil_yolov8n",
)

# --- Sel 4: evaluasi pada data TEST (catat angkanya untuk laporan) ---
metrics = model.val(data="DATASET_FOLDER/data.yaml", split="test")
print("mAP50    :", metrics.box.map50)
print("mAP50-95 :", metrics.box.map)
print("Precision:", metrics.box.mp)
print("Recall   :", metrics.box.mr)

# --- Sel 5: ambil hasil ---
# Download runs/mobil_yolov8n/weights/best.pt  -> taruh di folder app.py
# Grafik (results.png, confusion_matrix.png, val_batch*_pred.jpg) bisa
# dipakai untuk Gambar 3 dan 6 di laporan.
