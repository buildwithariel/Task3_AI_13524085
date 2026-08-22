# Task3_AI_13524085

DereDetector: klasifikasi 3 kelas dere archetype karakter anime (`deredere` / `kuudere` / `tsundere`) dari gambar + deskripsi kepribadian. Notebook lengkap (EDA, Experiment I/II/III, evaluasi, explainability, submission) ada di `notebooks/dere.ipynb`.

## Struktur Repo

```
README.md
requirements.txt
docs/                      (kosong, reserved buat laporan/dokumen tugas)
notebooks/
  dere.ipynb               notebook utama: EDA, training, evaluasi, explainability, submission
  submission.csv            hasil prediksi notebooks/data/test.csv
  fold_checkpoints/         5 checkpoint model final (fold1.pt..fold5.pt) — download manual, tidak ikut di-commit (.gitignore)
    fold1.pt .. fold5.pt
  data/                     dataset kompetisi
    train.csv               707 baris berlabel
    test.csv                302 baris tanpa label
    sample_submission.csv
    train/                  gambar train, dikelompokkan per kelas
      deredere/
      kuudere/
      tsundere/
    test/                   302 gambar test (tanpa subfolder kelas)
RealWorldTest/
  test.csv                  data uji coba di luar dataset kompetisi (foto + personality sendiri)
  test/                     2 foto untuk data di atas
  real-word-predictions.csv hasil prediksi test.csv di atas
src/
  predict.py                script inference: load 5 checkpoint fold, generate submission.csv + real-word-predictions.csv
```

## Model Akhir

Model final adalah 5 checkpoint fold Experiment II (DistilBERT + ResNet18 dual-encoder, partial fine-tune), dipakai sebagai ensemble lewat rata-rata probabilitas antar fold — ini pipeline dengan skor OOF macro F1 terbaik di notebook.

Google Drive: https://drive.google.com/drive/folders/1EtpuNzFGs1Gzh5YCrG5IWrtcHXc4Z5XF?usp=sharing

Isi folder (taruh di `notebooks/fold_checkpoints/`):
- fold1.pt
- fold2.pt
- fold3.pt
- fold4.pt
- fold5.pt

## Cara Run (Inference)

1. Buat & aktifkan virtual environment, lalu install dependency:
   ```
   python -m venv venv
   venv\Scripts\activate      # Windows
   source venv/bin/activate   # Linux/Mac

   pip install -r requirements.txt
   ```
   Notebook (`dere.ipynb`) dan `src/predict.py` dijalankan pakai venv yang sama ini (pilih `venv` sebagai kernel/interpreter-nya).
2. Download kelima checkpoint dari Google Drive di atas, taruh di `notebooks/fold_checkpoints/`.
3. Jalankan:
   ```
   python src/predict.py
   ```
   Otomatis generate:
   - `notebooks/submission.csv` — prediksi untuk `notebooks/data/test.csv`
   - `RealWorldTest/real-word-predictions.csv` — prediksi untuk `RealWorldTest/test.csv` (kalau foldernya ada)

Mau prediksi data baru di luar dua folder itu? Tambahkan file `test.csv` (kolom `character_id, character_name, file_name, personality`, tanpa `label`) + folder gambarnya, terus panggil `predict_csv(models, csv_path, image_dir, out_path)` dari `src/predict.py`. Kutip literal (`"`) di dalam field `personality` wajib di-escape jadi `""` supaya CSV-nya valid.

Buat lihat detail EDA, training, evaluasi, dan explainability-nya, buka `notebooks/dere.ipynb`.
