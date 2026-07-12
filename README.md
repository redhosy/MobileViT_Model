# MobileViT_Model

Repository ini berisi notebook Jupyter untuk pipeline klasifikasi penyakit daun cabai menggunakan arsitektur **MobileViT** dan **MobileNetV2**, mulai dari preprocessing dataset, training, evaluasi, analisis threshold, hingga konversi model ke format TFLite untuk deployment mobile.

## Arsitektur Model

| Model | Arsitektur | Fungsi | Kelas |
|-------|-----------|--------|-------|
| Disease Classifier | MobileViT (custom) | Klasifikasi penyakit daun cabai | 3 atau 4 kelas |
| Guard Model | MobileNetV2 (transfer learning) | Deteksi apakah gambar daun cabai atau bukan | 2 kelas |

---

## Daftar File

### 1. `mobilevit_pipeline.ipynb`
Pipeline lengkap untuk klasifikasi penyakit daun cabai **3 kelas** (`daun_bercak`, `daun_keriting`, `daun_sehat`) menggunakan arsitektur MobileViT.

**Isi notebook:**
- **Imports & Konfigurasi** - Setup library, seed, dan device (CUDA/CPU)
- **Dataset & Transforms** - Augmentasi data training (RandomCrop, HorizontalFlip, Rotation, ColorJitter) dan transformasi data validasi/test
- **Arsitektur Model** - Definisi lengkap MobileViT: MobileNetV2Block, Attention, TransformerEncoderBlock, MobileViTBlock
- **Training** - Training loop dengan Mixed Precision (AMP), CosineAnnealingLR scheduler, EarlyStopping, dan logging CSV
- **Evaluasi** - Classification report, confusion matrix, dan analisis confidence pada test set
- **Prediksi Gambar Tunggal** - Inferensi satu gambar dengan confidence check dan margin check
- **Analisis Threshold** - Mencari threshold optimal (Best F1, Knee-point, Safe) untuk keputusan prediksi
- **Konversi ke TFLite** - Konversi model PyTorch ke TFLite via ONNX

---

### 2. `mobilevit_pipeline_4kelas.ipynb`
Pipeline yang sama dengan `mobilevit_pipeline.ipynb` tetapi untuk **4 kelas** (`daun_bercak`, `daun_keriting`, `daun_sehat`, `non_daun_cabai`). Ditujukan untuk one-stage classification yang langsung mengklasifikasikan gambar non-daun cabai tanpa guard model.

---

### 3. `guard_model_complete.ipynb`
Pipeline lengkap untuk **Guard Model** yang berfungsi sebagai filter awal untuk mendeteksi apakah gambar yang diinput adalah daun cabai atau bukan, sebelum masuk ke model klasifikasi penyakit.

**Isi notebook:**
- **Dataset Pipeline** - Split dataset (70/15/15), augmentasi, dan DataLoader
- **Arsitektur Model** - MobileNetV2 pre-trained ImageNet dengan custom classifier head (1280 -> 256 -> 2)
- **Training Pipeline** - Two-stage transfer learning:
  - Stage 1: Train classifier head saja (15 epoch, LR=1e-3)
  - Stage 2: Fine-tune 4 layer terakhir MobileNetV2 (25 epoch, LR=1e-5)
- **Evaluasi** - Accuracy, precision, recall, F1, confusion matrix, analisis confidence
- **Threshold Analysis** - Analisis threshold optimal untuk memisahkan `daun_cabai` vs `non_daun_cabai`
- **Konversi TFLite** - Export model ke format TFLite via ONNX
- **Inference Test** - Test prediksi pada gambar tunggal dengan keputusan Accept/Unsure/Reject

---

### 4. `guard_model_export.ipynb`
Notebook khusus untuk mengkonversi Guard Model (MobileNetV2) dari PyTorch ke TFLite dengan **Post-Training Quantization INT8**.

**Pipeline konversi:**
PyTorch (.pth) -> ONNX -> TensorFlow SavedModel -> TFLite INT8

**Fitur:**
- Menggunakan 200 gambar kalibrasi dari dataset training untuk quantization
- Menghasilkan model yang jauh lebih kecil (~2-4 MB vs ~14 MB Float32)
- Verifikasi model hasil konversi (input/output shape, test inferensi)

---

### 5. `konversi_tflite.ipynb`
Notebook khusus untuk mengkonversi model MobileViT (klasifikasi penyakit) dari PyTorch ke TFLite.

**Pipeline konversi:**
PyTorch (.pth) -> ONNX -> TFLite (via onnx2tf)

**Opsi kelas:**
- **3 kelas (default):** `daun_bercak`, `daun_keriting`, `daun_sehat`
- **4 kelas (uncomment):** `daun_bercak`, `daun_keriting`, `daun_sehat`, `daun_lainnya`

---

### 6. `analisis_threshold.ipynb`
Notebook untuk analisis threshold optimal pada kedua model (disease dan guard) berdasarkan data test.

**Threshold yang dicari:**
- **Best F1** - Threshold dengan F1-Score tertinggi
- **Knee-point** - Titik elbow pada kurva F1 menggunakan metode perpendicular distance
- **Safe Threshold** - Threshold dengan FP=0 atau minimal (paling konservatif)

**Metrik yang dianalisis:**
- **Disease Model:** Precision, Recall, F1, Accepted/Rejected count, Accepted Accuracy, Wrong Accepted
- **Guard Model:** Precision, Recall, F1, False Accept Rate (FAR), False Reject Rate (FRR), TP/FP/FN/TN

---

### 7. `split_dataset.ipynb`
Utility notebook untuk membagi dataset menjadi train/val/test dengan rasio **70/15/15**.

**Fitur:**
- Mendukung multiple kelas
- Menggunakan `train_test_split` dari scikit-learn dengan random state untuk reproducibility
- Menyalan file ke struktur folder `train/`, `val/`, `test/`

---

### 8. `removebg_image.ipynb`
Utility notebook untuk menghapus background gambar dataset menggunakan library **rembg** (model U2-Net) dan menggantinya dengan warna abu-abu muda `(240, 240, 240)`.

**Kegunaan:** Membersihkan background dataset agar model fokus pada objek daun, bukan background.

---

## Struktur Folder Dataset

```
dataset/
├── train/
│   ├── daun_bercak/
│   ├── daun_keriting/
│   ├── daun_sehat/
│   └── non_daun_cabai/  (opsional, untuk 4 kelas)
├── val/
│   └── ...
└── test/
    └── ...
```

## Requirements

```
torch
torchvision
numpy
matplotlib
seaborn
scikit-learn
Pillow
onnx
onnx2tf
tensorflow
rembg
tqdm
```

## Alur Kerja (Two-Stage Classification)

```
Gambar Input
    │
    ▼
┌─────────────┐
│ Guard Model  │  (MobileNetV2 - 2 kelas)
│ daun_cabai / │
│ non_daun_cabai│
└──────┬──────┘
       │ Jika daun_cabai
       ▼
┌──────────────────┐
│ Disease Model     │  (MobileViT - 3 kelas)
│ daun_bercak /     │
│ daun_keriting /   │
│ daun_sehat        │
└──────────────────┘
```
