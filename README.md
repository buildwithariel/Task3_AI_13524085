# Task3_AI_13524085

DereDetector: klasifikasi 3 kelas dere archetype karakter anime (`deredere` / `kuudere` / `tsundere`) dari gambar + deskripsi kepribadian. Notebook lengkap (EDA, Experiment I/II/III, evaluasi, explainability, submission) ada di `notebooks/dere.ipynb`.

## Model Akhir

Model final adalah 5 checkpoint fold Experiment II (DistilBERT + ResNet18 dual-encoder, partial fine-tune), dipakai sebagai ensemble lewat rata-rata probabilitas antar fold — ini pipeline dengan skor OOF macro F1 terbaik di notebook.

Google Drive: [ISI_LINK_DRIVE]

Isi folder (taruh di `notebooks/fold_checkpoints/`):
- fold1.pt
- fold2.pt
- fold3.pt
- fold4.pt
- fold5.pt

## Cara Inference

1. Download kelima file di atas, taruh di `notebooks/fold_checkpoints/`.
2. Buka `notebooks/dere.ipynb`, jalankan cell setup + definisi model (cell "Setup" sampai cell yang mendefinisikan `DereClassifier`/`build_model`/`load_fold_model`) — cell "Experiment II" akan otomatis memuat kelima checkpoint tanpa training ulang begitu file-nya sudah ada.
3. Jalankan cell berikut untuk prediksi satu karakter baru:

```python
fold_paths = sorted(glob.glob(os.path.join(CHECKPOINT_DIR, "fold*.pt")))
models = [load_fold_model(p) for p in fold_paths]

sample = pd.DataFrame([{
    "file_name": "nama_file_gambar.jpg",  # taruh gambarnya di notebooks/data/test/
    "personality": "deskripsi kepribadian karakter di sini",
}])
loader = DataLoader(
    DereDataset(sample, resolve_test_image_path, eval_image_transform, has_label=False),
    batch_size=1,
)

probs = np.mean([predict_probs(m, loader) for m in models], axis=0)
print(LABELS[probs.argmax(axis=1)[0]])
```

## Bonus

YouTube: [ISI_LINK_YOUTUBE]
