import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2
import os
import time

# ─────────────────────────────────────────────
# Konfigurasi halaman
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="TeaLeaf Classifier",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CSS Kustom
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');

:root {
    --green-dark  : #1a3d2b;
    --green-mid   : #2d6a4f;
    --green-light : #52b788;
    --green-pale  : #b7e4c7;
    --cream       : #f8f4e9;
    --gold        : #c9a84c;
    --text-dark   : #1a1a1a;
    --text-mid    : #4a4a4a;
    --white       : #ffffff;
    --shadow      : 0 8px 32px rgba(26,61,43,0.12);
}
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--cream);
    color: var(--text-dark);
}
.main-header {
    background: linear-gradient(135deg, var(--green-dark) 0%, var(--green-mid) 60%, var(--green-light) 100%);
    border-radius: 20px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
    box-shadow: var(--shadow);
}
.main-header::before {
    content: '🍃';
    position: absolute;
    right: 2rem;
    top: 50%;
    transform: translateY(-50%);
    font-size: 7rem;
    opacity: 0.15;
}
.main-header h1 {
    font-family: 'DM Serif Display', serif;
    color: var(--white) !important;
    font-size: 2.6rem !important;
    margin-bottom: 0.3rem !important;
    letter-spacing: -0.5px;
}
.main-header p {
    color: var(--green-pale) !important;
    font-size: 1rem;
    font-weight: 300;
    margin: 0 !important;
}
.class-card {
    background: var(--white);
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
    border-left: 5px solid;
    box-shadow: 0 2px 12px rgba(0,0,0,0.06);
    transition: transform 0.2s;
}
.class-card:hover { transform: translateX(4px); }
.class-card.T1 { border-color: #2d6a4f; }
.class-card.T2 { border-color: #52b788; }
.class-card.T3 { border-color: #c9a84c; }
.class-card.T4 { border-color: #e07b4a; }
.class-card h4 {
    font-family: 'DM Serif Display', serif;
    font-size: 1.15rem;
    margin-bottom: 0.25rem;
}
.class-card p {
    font-size: 0.85rem;
    color: var(--text-mid);
    margin: 0;
    line-height: 1.5;
}
.upload-hint {
    background: linear-gradient(135deg, #e8f5ee, #f0faf4);
    border: 2px dashed var(--green-light);
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    color: var(--green-mid);
    font-size: 0.95rem;
}
.footer {
    text-align: center;
    padding: 1.5rem;
    color: var(--text-mid);
    font-size: 0.82rem;
    border-top: 1px solid #ddd;
    margin-top: 3rem;
}
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
section[data-testid="stSidebar"] {
    background: var(--green-dark);
}
section[data-testid="stSidebar"] * {
    color: var(--green-pale) !important;
}
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: var(--white) !important;
    font-family: 'DM Serif Display', serif;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Konstanta
# ─────────────────────────────────────────────
IMG_SIZE    = (224, 224)
CLASS_NAMES = ["T1", "T2", "T3", "T4"]
N_TTA       = 7
MODEL_PATH  = "mobilenetv2_tealeaf_final.keras"

CLASS_INFO = {
    "T1": {
        "label" : "Kualitas Terbaik",
        "emoji" : "🌟",
        "usia"  : "1–2 hari setelah panen",
        "desc"  : "Daun termuda dan terbaik. Warna hijau segar cerah, tekstur lembut, kandungan nutrisi tertinggi.",
        "color" : "#2d6a4f",
        "bg"    : "#e8f5ee",
    },
    "T2": {
        "label" : "Kualitas Baik",
        "emoji" : "✅",
        "usia"  : "3–4 hari setelah panen",
        "desc"  : "Daun muda dengan kualitas baik. Masih memiliki warna hijau segar dan kandungan nutrisi yang tinggi.",
        "color" : "#52b788",
        "bg"    : "#f0faf4",
    },
    "T3": {
        "label" : "Kualitas Sedang",
        "emoji" : "⚠️",
        "usia"  : "5–7 hari setelah panen",
        "desc"  : "Daun mulai menua. Warna sedikit lebih tua, tekstur agak lebih keras, kualitas di bawah rata-rata.",
        "color" : "#c9a84c",
        "bg"    : "#fdf8ec",
    },
    "T4": {
        "label" : "Kualitas Buruk",
        "emoji" : "❌",
        "usia"  : "7+ hari setelah panen",
        "desc"  : "Daun tua, tidak cocok untuk penyeduhan. Warna hijau tua pekat, tekstur keras, kualitas rendah.",
        "color" : "#e07b4a",
        "bg"    : "#fdf0e8",
    },
}


# ─────────────────────────────────────────────
# FocalLoss — WAJIB di luar load_model & cache
# ─────────────────────────────────────────────
def get_register_decorator():
    try:
        return tf.keras.saving.register_keras_serializable(package="Custom")
    except AttributeError:
        try:
            return tf.keras.utils.register_keras_serializable(package="Custom")
        except AttributeError:
            return lambda cls: cls

register_serializable = get_register_decorator()

@register_serializable
class FocalLoss(tf.keras.losses.Loss):
    def __init__(self, gamma=2.0, alpha=None, **kwargs):
        super().__init__(**kwargs)
        self.gamma = gamma
        self.alpha = alpha if alpha is not None else [1.0] * 4

    def call(self, y_true, y_pred):
        y_pred  = tf.clip_by_value(y_pred, 1e-7, 1.0)
        ce_loss = -y_true * tf.math.log(y_pred)
        pt      = tf.reduce_sum(y_true * y_pred, axis=-1, keepdims=True)
        focal_w = tf.pow(1.0 - pt, self.gamma)
        alpha_t = tf.reduce_sum(
            y_true * tf.constant(self.alpha, dtype=tf.float32),
            axis=-1, keepdims=True
        )
        return tf.reduce_mean(tf.reduce_sum(alpha_t * focal_w * ce_loss, axis=-1))

    def get_config(self):
        config = super().get_config()
        config.update({"gamma": self.gamma, "alpha": self.alpha})
        return config


# ─────────────────────────────────────────────
# Load Model
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model(
            MODEL_PATH,
            custom_objects={"FocalLoss": FocalLoss}
        )
        return model, None
    except Exception as e:
        return None, str(e)


# ─────────────────────────────────────────────
# TTA Augmentation
# ─────────────────────────────────────────────
tta_augment = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
], name="tta_aug")


# ─────────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────────
def crop_center(img_pil, crop_ratio=0.80):
    """
    Crop bagian tengah gambar untuk mengurangi background
    dan membantu Grad-CAM lebih fokus ke daun.
    """
    w, h    = img_pil.size
    new_w   = int(w * crop_ratio)
    new_h   = int(h * crop_ratio)
    left    = (w - new_w) // 2
    top     = (h - new_h) // 2
    right   = left + new_w
    bottom  = top  + new_h
    return img_pil.crop((left, top, right, bottom))


def preprocess_image(img_pil):
    """PIL Image → numpy array RAW [0,255] float32 ukuran 224x224."""
    img = img_pil.convert("RGB").resize(IMG_SIZE)
    return np.array(img, dtype=np.float32)


def predict_with_tta(model, img_arr):
    """Prediksi dengan TTA — augmentasi pada RAW dulu, baru preprocess."""
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    img_raw  = tf.expand_dims(img_arr, axis=0)
    img_prep = preprocess_input(img_raw.numpy().copy())
    all_preds = [model.predict(img_prep, verbose=0)[0]]

    for _ in range(N_TTA):
        aug_raw  = tta_augment(img_raw, training=True).numpy()
        aug_prep = preprocess_input(aug_raw.copy())
        all_preds.append(model.predict(aug_prep, verbose=0)[0])

    return np.mean(all_preds, axis=0)


def make_gradcam(img_arr, model):
    """
    Grad-CAM++ untuk fokus lebih tepat ke objek utama.
    Menggunakan layer conv terakhir yang bisa diakses dari feature map.
    """
    try:
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

        base_submodel = None
        for layer in model.layers:
            if hasattr(layer, 'layers'):
                base_submodel = layer
                break
        if base_submodel is None:
            return None

        head_layers = []
        found = False
        for layer in model.layers:
            if layer is base_submodel:
                found = True
                continue
            if found:
                head_layers.append(layer)

        img_raw  = tf.expand_dims(img_arr, axis=0)
        img_prep = preprocess_input(img_raw.numpy().copy())

        @tf.function
        def forward(x):
            with tf.GradientTape() as tape:
                fm = base_submodel(x, training=False)
                tape.watch(fm)
                out = fm
                for hl in head_layers:
                    out = hl(out, training=False)
                score = out[:, tf.argmax(out[0])]
            grads = tape.gradient(score, fm)
            return fm, grads, out

        fm, grads, predictions = forward(img_prep)

        # Grad-CAM++ weighting — lebih akurat dari Grad-CAM biasa
        grads_val   = grads.numpy()[0]
        fm_val      = fm.numpy()[0]

        # Hitung bobot alpha (Grad-CAM++)
        grads_sq    = grads_val ** 2
        grads_cube  = grads_val ** 3
        sum_fm      = np.sum(fm_val, axis=(0, 1))
        alpha_denom = 2 * grads_sq + sum_fm[np.newaxis, np.newaxis, :] * grads_cube
        alpha_denom = np.where(alpha_denom != 0, alpha_denom, 1e-8)
        alpha       = grads_sq / alpha_denom
        weights     = np.sum(alpha * np.maximum(grads_val, 0), axis=(0, 1))

        # Buat CAM
        cam = np.sum(weights * fm_val, axis=-1)
        cam = np.maximum(cam, 0)

        # Normalisasi
        if cam.max() > 0:
            cam = cam / cam.max()

        # Resize ke ukuran gambar
        heatmap       = cv2.resize(cam, IMG_SIZE)

        # Threshold bawah untuk kurangi noise background
        # Hanya tampilkan area dengan aktivasi > 40%
        heatmap       = np.where(heatmap > 0.4, heatmap, heatmap * 0.2)

        heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

        # Alpha blending lebih transparan di area aktivasi rendah
        alpha_mask    = heatmap[:, :, np.newaxis]
        overlay       = np.clip(
            img_arr * (1 - alpha_mask * 0.6) + heatmap_color * alpha_mask * 0.6,
            0, 255
        ).astype(np.uint8)

        return overlay
    except Exception:
        return None


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🍃 TeaLeaf Classifier")
    st.markdown("---")
    st.markdown("### Tentang Aplikasi")
    st.markdown(
        "Aplikasi ini mengklasifikasikan kualitas daun teh "
        "*Camellia sinensis* ke dalam 4 kategori berdasarkan usia panen."
    )
    st.markdown("---")
    st.markdown("### Kategori Kualitas")
    for cls, info in CLASS_INFO.items():
        st.markdown(f"**{cls}** — {info['emoji']} {info['label']}")
        st.markdown(f"<small>{info['usia']}</small>", unsafe_allow_html=True)
        st.markdown("")

    st.markdown("---")
    st.markdown("### Pengaturan")
    use_tta      = st.toggle("Gunakan TTA", value=True,
                             help="Test Time Augmentation meningkatkan akurasi prediksi")
    show_gradcam = st.toggle("Tampilkan Grad-CAM", value=True,
                              help="Visualisasi area perhatian model pada gambar")
    use_crop     = st.toggle("Auto Crop Tengah", value=False,
                              help="Crop bagian tengah gambar agar Grad-CAM lebih fokus ke daun")

    st.markdown("---")
    st.markdown("### Model Info")
    st.markdown("- **Arsitektur:** MobileNetV2")
    st.markdown("- **Input:** 224 × 224 px")
    st.markdown("- **Loss:** Focal Loss (γ=2.0)")
    st.markdown("- **TTA:** 7 augmentasi/gambar")
    st.markdown("- **Test Accuracy:** 79.36%")
    st.markdown("- **AUC-ROC:** 0.9584")


# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>Klasifikasi Kualitas Daun Teh</h1>
    <p>Implementasi MobileNetV2 · Transfer Learning · Focal Loss · Test Time Augmentation</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Load Model
# ─────────────────────────────────────────────
model, error = load_model()

if error:
    st.error(f"❌ Gagal memuat model: `{error}`")
    st.info(f"Pastikan file `{MODEL_PATH}` ada di direktori yang sama dengan `app.py`")
    st.stop()

st.success(f"✅ Model berhasil dimuat — `{MODEL_PATH}`")


# ─────────────────────────────────────────────
# Area Upload
# ─────────────────────────────────────────────
st.markdown("### 📤 Upload Gambar Daun Teh")

uploaded_file = st.file_uploader(
    "Pilih gambar (JPG, PNG, JPEG, WEBP)",
    type=["jpg", "jpeg", "png", "webp"],
    help="Upload foto daun teh dari dataset atau foto asli"
)

# Tombol hapus gambar
if uploaded_file is not None:
    col_reset = st.columns([5, 1])[1]
    with col_reset:
        if st.button("🗑️ Hapus", use_container_width=True):
            st.rerun()

if uploaded_file is None:
    st.markdown("""
    <div class="upload-hint">
        <div style="font-size:3rem;margin-bottom:0.5rem">🍃</div>
        <strong>Upload gambar daun teh untuk memulai klasifikasi</strong><br>
        Format yang didukung: JPG, JPEG, PNG, WEBP<br>
        <small>Tips: Gunakan foto dengan pencahayaan yang baik dan fokus pada daun</small>
    </div>
    """, unsafe_allow_html=True)

else:
    # ── Load & opsional crop ──────────────────
    img_pil_original = Image.open(uploaded_file)

    if use_crop:
        img_pil = crop_center(img_pil_original, crop_ratio=0.80)
        st.caption("✂️ Auto Crop aktif — menampilkan 80% bagian tengah gambar")
    else:
        img_pil = img_pil_original

    img_arr = preprocess_image(img_pil)  # RAW [0,255] float32

    col_img, col_result = st.columns([1, 1], gap="large")

    with col_img:
        st.markdown("#### 🖼️ Gambar Input")
        st.image(img_pil, use_container_width=True,
                 caption=f"📁 {uploaded_file.name}")

    with col_result:
        st.markdown("#### 🔍 Hasil Prediksi")

        with st.spinner("Menganalisis gambar..."):
            time.sleep(0.3)
            if use_tta:
                probs = predict_with_tta(model, img_arr)
            else:
                from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
                img_prep = preprocess_input(np.expand_dims(img_arr.copy(), axis=0))
                probs    = model.predict(img_prep, verbose=0)[0]

        pred_idx   = np.argmax(probs)
        pred_class = CLASS_NAMES[pred_idx]
        confidence = probs[pred_idx]
        info       = CLASS_INFO[pred_class]

        # Badge hasil prediksi
        st.markdown(f"""
        <div style="background:{info['bg']};border:2px solid {info['color']};
                    border-radius:16px;padding:1.5rem;margin-bottom:1rem;
                    text-align:center;">
            <div style="font-size:3rem">{info['emoji']}</div>
            <div style="font-family:'DM Serif Display',serif;font-size:2rem;
                        color:{info['color']};font-weight:bold;">{pred_class}</div>
            <div style="font-size:1.1rem;color:{info['color']};
                        font-weight:600">{info['label']}</div>
            <div style="font-size:0.85rem;color:#666;margin-top:0.3rem">
                {info['usia']}
            </div>
            <div style="font-size:1.8rem;font-weight:700;color:{info['color']};
                        margin-top:0.8rem">{confidence:.1%}</div>
            <div style="font-size:0.8rem;color:#888">Tingkat Keyakinan</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"*{info['desc']}*")

        mode = "TTA (7 augmentasi)" if use_tta else "Tanpa TTA"
        st.caption(f"🔧 Mode: {mode}")

    # ── Probabilitas per Kelas ──────────────────
    st.markdown("---")
    st.markdown("### 📊 Distribusi Probabilitas per Kelas")

    colors = {"T1": "#2d6a4f", "T2": "#52b788", "T3": "#c9a84c", "T4": "#e07b4a"}
    cols   = st.columns(4)

    for i, (cls, prob) in enumerate(zip(CLASS_NAMES, probs)):
        inf      = CLASS_INFO[cls]
        col      = colors[cls]
        is_pred  = cls == pred_class
        border   = f"3px solid {col}" if is_pred else "1px solid #eee"
        shadow   = "0 4px 16px rgba(0,0,0,0.1)" if is_pred else "none"
        with cols[i]:
            st.markdown(f"""
            <div style="background:white;border:{border};border-radius:14px;
                        padding:1rem;text-align:center;box-shadow:{shadow}">
                <div style="font-size:1.6rem">{inf['emoji']}</div>
                <div style="font-family:'DM Serif Display',serif;font-size:1.3rem;
                            color:{col};font-weight:bold">{cls}</div>
                <div style="font-size:1.5rem;font-weight:700;color:{col}">
                    {prob:.1%}
                </div>
                <div style="height:8px;background:#eee;border-radius:999px;margin-top:0.5rem">
                    <div style="height:100%;width:{prob*100:.1f}%;
                                background:{col};border-radius:999px"></div>
                </div>
                <div style="font-size:0.75rem;color:#888;margin-top:0.4rem">
                    {inf['label']}
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ── Grad-CAM ──────────────────────────────
    if show_gradcam:
        st.markdown("---")
        st.markdown("### 🔥 Grad-CAM — Area Perhatian Model")

        with st.spinner("Membuat visualisasi Grad-CAM..."):
            overlay = make_gradcam(img_arr, model)

        if overlay is not None:
            col_orig, col_cam = st.columns(2, gap="medium")
            with col_orig:
                st.image(img_pil, caption="Gambar Input",
                         use_container_width=True)
            with col_cam:
                st.image(overlay, caption="Grad-CAM Overlay",
                         use_container_width=True)
            st.caption(
                "🔴 **Merah/Kuning** = area paling diperhatikan model  "
                "| 🔵 **Biru** = area kurang relevan  "
                "| Aktifkan **Auto Crop** di sidebar jika fokus melenceng"
            )
        else:
            st.warning("⚠️ Grad-CAM tidak dapat dibuat untuk gambar ini.")

    # ── Info Kelas Lengkap ─────────────────────
    st.markdown("---")
    st.markdown("### 📖 Informasi Lengkap Kategori Kualitas")

    c1, c2 = st.columns(2)
    for i, (cls, info) in enumerate(CLASS_INFO.items()):
        col     = c1 if i % 2 == 0 else c2
        is_pred = cls == pred_class
        bg      = info['bg'] if is_pred else "white"
        pred_tag = (
            f'<p style="color:{info["color"]};font-weight:600;font-size:0.85rem">'
            f'← Prediksi Anda</p>'
        ) if is_pred else ''
        with col:
            st.markdown(f"""
            <div class="class-card {cls}" style="background:{bg};">
                <h4 style="color:{info['color']}">{info['emoji']} {cls} — {info['label']}</h4>
                <p><strong>⏱️ Usia:</strong> {info['usia']}</p>
                <p>{info['desc']}</p>
                {pred_tag}
            </div>
            """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────
st.markdown("""
<div class="footer">
    🍃 <strong>TeaLeaf Quality Classifier</strong> &nbsp;|&nbsp;
    Implementasi MobileNetV2 · Transfer Learning · Focal Loss · TTA<br>
    Dataset: TeaLeafAgeQuality (Kabir et al., 2024) &nbsp;|&nbsp;
    Accuracy: 79.36% · AUC-ROC: 0.9584
</div>
""", unsafe_allow_html=True)
