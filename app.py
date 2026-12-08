"""
Aplikasi Streamlit — Klasifikasi Jenis Sampah (Organik, Anorganik, B3)
Membandingkan prediksi CNN from scratch dan Transfer Learning (MobileNetV2).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

# ----------------------------------------------------------
# Konfigurasi halaman
# ----------------------------------------------------------
st.set_page_config(page_title="Klasifikasi Sampah", page_icon="♻️", layout="wide")

MODEL_DIR = Path(__file__).parent / "models"
MODEL_FILES = {
    "CNN (From Scratch)": "model_cnn.keras",
    "Transfer Learning (MobileNetV2)": "model_transfer_learning.keras",
}

# Informasi edukatif untuk setiap kelas (ditampilkan setelah prediksi)
INFO_KELAS = {
    "organik": {
        "judul": "Sampah Organik", "warna": "#2E7D32", "ikon": "🍂",
        "deskripsi": "Sampah yang berasal dari makhluk hidup dan dapat terurai secara alami.",
        "contoh": "kulit buah, sisa sayur, sisa makanan, daun kering, cangkang telur",
        "kelola": "Buang ke tempat sampah hijau. Dapat diolah menjadi kompos, pupuk cair, "
                  "atau pakan maggot (BSF).",
    },
    "anorganik": {
        "judul": "Sampah Anorganik", "warna": "#F9A825", "ikon": "🥤",
        "deskripsi": "Sampah yang sulit atau tidak dapat terurai secara alami.",
        "contoh": "botol plastik, kantong plastik, kaleng minuman, kardus, kertas, kaca",
        "kelola": "Buang ke tempat sampah kuning. Bersihkan dan pilah agar bisa didaur ulang "
                  "atau disetor ke bank sampah.",
    },
    "b3": {
        "judul": "Sampah B3 (Bahan Berbahaya dan Beracun)", "warna": "#C62828", "ikon": "☣️",
        "deskripsi": "Sampah yang mengandung zat berbahaya bagi kesehatan dan lingkungan.",
        "contoh": "baterai bekas, lampu bekas, obat kedaluwarsa, kaleng aerosol, kemasan pestisida",
        "kelola": "Buang ke tempat sampah merah atau titik pengumpulan B3. Jangan dibakar, "
                  "dicampur sampah lain, atau dibuang ke saluran air.",
    },
}


# ----------------------------------------------------------
# Memuat model & label (di-cache agar tidak dimuat ulang setiap interaksi)
# ----------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model...")
def muat_model():
    import keras  # import di sini agar halaman tampil lebih cepat
    return {nama: keras.models.load_model(MODEL_DIR / file, compile=False)
            for nama, file in MODEL_FILES.items()}


@st.cache_data
def muat_label():
    with open(MODEL_DIR / "label_map.json") as f:
        data = json.load(f)
    return data["kelas"], tuple(data["img_size"])


@st.cache_data
def muat_hasil_evaluasi():
    path = MODEL_DIR / "hasil_evaluasi.json"
    if not path.exists():
        return None
    with open(path) as f:
        return pd.DataFrame(json.load(f))


def siapkan_gambar(img, img_size):
    # Preprocessing SAMA dengan notebook: koreksi EXIF → RGB → resize LANCZOS → array 0–255
    img = ImageOps.exif_transpose(img).convert("RGB")
    img = img.resize(img_size, Image.Resampling.LANCZOS)
    return np.expand_dims(np.asarray(img, dtype="float32"), 0)


def tampilkan_prediksi(nama_model, prob, kelas):
    idx = int(np.argmax(prob))
    info = INFO_KELAS.get(kelas[idx], {"judul": kelas[idx], "warna": "#555", "ikon": "🗑️"})
    st.markdown(f"**{nama_model}**")
    st.markdown(
        f"<div style='background:{info['warna']};color:white;padding:10px 14px;border-radius:8px;"
        f"font-size:1.15rem;font-weight:600'>{info['ikon']} {info['judul']} — {prob[idx]:.1%}</div>",
        unsafe_allow_html=True)
    # Probabilitas setiap kelas, diurutkan dari terbesar
    for i in np.argsort(prob)[::-1]:
        st.progress(float(prob[i]), text=f"{kelas[i].upper()}: {prob[i]:.1%}")
    return kelas[idx]


# ----------------------------------------------------------
# Tampilan utama
# ----------------------------------------------------------
st.title("♻️ Klasifikasi Jenis Sampah")
st.caption("Proyek Akhir Artificial Intelligence for Education — "
           "perbandingan CNN from scratch dan Transfer Learning (MobileNetV2)")

kelas, img_size = muat_label()
tab_prediksi, tab_perbandingan, tab_tentang = st.tabs(
    ["🔍 Prediksi", "📊 Perbandingan Model", "ℹ️ Tentang"])

with tab_prediksi:
    kiri, kanan = st.columns([1, 1.3], gap="large")
    with kiri:
        sumber = st.radio("Sumber gambar", ["Upload foto", "Kamera"], horizontal=True)
        if sumber == "Upload foto":
            berkas = st.file_uploader("Pilih foto sampah", type=["jpg", "jpeg", "png", "webp"])
        else:
            berkas = st.camera_input("Ambil foto sampah")
        pilihan = st.multiselect("Model yang digunakan", list(MODEL_FILES),
                                 default=list(MODEL_FILES))
        if berkas is not None:
            gambar = Image.open(berkas)
            st.image(ImageOps.exif_transpose(gambar), caption="Gambar input",
                     width="stretch")

    with kanan:
        if berkas is None:
            st.info("Unggah atau ambil foto sampah untuk melihat hasil klasifikasi.")
        elif not pilihan:
            st.warning("Pilih minimal satu model.")
        else:
            models = muat_model()
            x = siapkan_gambar(gambar, img_size)
            hasil = {}
            kolom = st.columns(len(pilihan))
            for kol, nama in zip(kolom, pilihan):
                with kol:
                    prob = models[nama].predict(x, verbose=0)[0]
                    hasil[nama] = tampilkan_prediksi(nama, prob, kelas)

            if len(set(hasil.values())) > 1:
                st.warning("Kedua model memberikan jawaban berbeda — perhatikan probabilitasnya.")

            # Penjelasan edukatif berdasarkan model pertama yang dipilih
            info = INFO_KELAS.get(hasil[pilihan[0]])
            if info:
                st.divider()
                st.subheader(f"{info['ikon']} {info['judul']}")
                st.write(info["deskripsi"])
                st.markdown(f"**Contoh:** {info['contoh']}")
                st.markdown(f"**Cara pengelolaan:** {info['kelola']}")

with tab_perbandingan:
    df = muat_hasil_evaluasi()
    if df is None:
        st.info("File hasil_evaluasi.json belum tersedia di folder models/.")
    else:
        st.subheader("Hasil evaluasi pada data test")
        metrik = ["Accuracy", "Precision", "Recall", "F1-Score"]
        tabel = df.copy().astype(object)
        for m in tabel.index:
            fmt = "{:.4f}" if m in metrik else ("{:,.0f}" if "Parameter" in m else "{:.1f}")
            tabel.loc[m] = df.loc[m].map(fmt.format)
        st.dataframe(tabel, width="stretch")
        st.bar_chart(df.loc[metrik], stack=False, height=320)

with tab_tentang:
    st.markdown(f"""
**Dataset:** foto asli hasil jepretan kelompok, {len(kelas)} kelas ({', '.join(k.upper() for k in kelas)}).

**Model 1 — CNN from scratch:** 4 blok Conv2D + BatchNormalization + MaxPooling, GlobalAveragePooling,
Dense 128 + Dropout, output softmax. Dilatih dari nol.

**Model 2 — Transfer Learning:** MobileNetV2 pretrained ImageNet sebagai ekstraktor fitur,
ditambah classifier head baru, lalu fine-tuning layer atas.

**Input:** gambar diubah ke {img_size[0]}×{img_size[1]} piksel. Normalisasi dan augmentasi sudah
menjadi bagian dari model.
""")
