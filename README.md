# Handwriting Recognition menggunakan HOG dan SVM

## Deskripsi Proyek

Proyek ini bertujuan untuk mengenali digit (0–9) dan karakter alfabet (a–z) tulisan tangan menggunakan metode Histogram of Oriented Gradients (HOG) sebagai ekstraksi fitur dan Support Vector Machine (SVM) sebagai algoritma klasifikasi.

Sistem ini dirancang untuk mengenali satu karakter per citra dan tidak ditujukan untuk pengenalan kata atau kalimat.

---

## Dataset

Dataset terdiri dari citra tulisan tangan yang dikumpulkan secara manual. Setiap karakter disimpan dalam folder sesuai label kelasnya.

Contoh struktur dataset:
dataset/images/
├── 0/
├── 1/
├── ...
├── a/
├── b/
└── ...

Label diperoleh langsung dari nama folder (folder-based labeling). Data augmentation digunakan untuk meningkatkan variasi data latih.

---

## Metodologi

Tahapan pemrosesan citra dalam proyek ini adalah:

1. Data augmentation pada citra mentah
2. Preprocessing citra (grayscale, blur, adaptive threshold, resize)
3. Ekstraksi fitur menggunakan Histogram of Oriented Gradients (HOG)
4. Normalisasi fitur menggunakan StandardScaler
5. Klasifikasi menggunakan Support Vector Machine (SVM)
6. Evaluasi model menggunakan classification report dan confusion matrix

---

## Cara Menjalankan Program

1. Install dependensi: pip install -r requirements.txt
2. python rename_dataset.py (opsional / ini skip aja)
3. python augment_dataset.py (opsional / ini skip aja)
4. python -m src.check_dataset
5. python -m src.build_features
6. python train.py
7. python predict.py --img dataset/images/0/01.png
8. streamlit run app.py

---

## Kesimpulan

HOG efektif mengekstraksi fitur bentuk karakter dan SVM mampu melakukan klasifikasi multi-kelas tulisan tangan.
