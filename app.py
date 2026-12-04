from __future__ import annotations

import io
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError


# -----------------------------------------------------------------------------
# Paths and configuration
# -----------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "grovyn_leaf_classifier.keras"
CLASS_NAMES_PATH = APP_DIR / "class_names.json"
DATA_DIR = APP_DIR / "app_data"
HISTORY_PATH = DATA_DIR / "monitoring_history.csv"
HISTORY_BACKUP_PATH = DATA_DIR / "monitoring_history_before_record_type.csv"
IMAGE_SIZE = (224, 224)

HISTORY_COLUMNS = [
    "timestamp",
    "site_id",
    "plant_id",
    "image_filename",
    "predicted_class",
    "confidence",
    "record_type",
]

RECORD_TYPE_LABELS = {
    "field_observation": "Pengamatan lapangan",
    "application_test": "Pengujian aplikasi",
    "simulation": "Simulasi monitoring",
    "unclassified": "Belum dikategorikan",
}
RECORD_TYPE_CODES = {label: code for code, label in RECORD_TYPE_LABELS.items()}
ANALYSIS_RECORD_TYPE_CODES = ["application_test", "simulation", "field_observation"]
ANALYSIS_RECORD_OPTIONS = [
    "Pengujian aplikasi",
    "Simulasi monitoring",
    "Pengamatan lapangan",
]

st.set_page_config(
    page_title="Grovyn AI | Mangrove Monitoring",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------------------------------------------------------
# Styling
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
      .stApp { background: #f7f8f3; }
      [data-testid="stHeader"] { background: rgba(247,248,243,0.90); }
      .main .block-container { padding-top: 1.45rem; padding-bottom: 3rem; }
      .grovyn-hero {
        background: linear-gradient(120deg, #e8f0df 0%, #f1f3e9 100%);
        border: 1px solid #d8e2ce; border-radius: 18px;
        padding: 1.35rem 1.55rem; margin-bottom: 1.25rem;
      }
      .grovyn-hero h1 { color: #354b36; margin: 0 0 .25rem 0; }
      .grovyn-hero p { color: #526653; margin: 0; font-size: 1.02rem; }
      .section-note { color: #667466; font-size: .90rem; }
      .eyebrow {
        color: #65745b; font-size: .76rem; font-weight: 700;
        letter-spacing: .10em; text-transform: uppercase; margin-bottom: .2rem;
      }
      div[data-testid="stMetric"] {
        background: #ffffff; border: 1px solid #e3e8dc;
        padding: .85rem 1rem; border-radius: 14px;
      }
      div[data-testid="stMetricLabel"] { color: #667466; }
      div[data-testid="stMetricValue"] { color: #354b36; }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Model and data helpers
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model AI Grovyn...")
def load_model_and_classes():
    missing = [p.name for p in (MODEL_PATH, CLASS_NAMES_PATH) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "File berikut belum ditemukan di folder aplikasi: " + ", ".join(missing)
        )

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    with CLASS_NAMES_PATH.open("r", encoding="utf-8") as file:
        class_names = json.load(file)

    if not isinstance(class_names, list) or len(class_names) != 3:
        raise ValueError("class_names.json harus berisi daftar 3 nama kelas.")
    return model, class_names


def prepare_image(image: Image.Image) -> np.ndarray:
    """Prepare RGB image; the saved model graph includes its own Rescaling layer."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32)
    return np.expand_dims(array, axis=0)  # Keep pixel range 0..255 for model Rescaling.


def display_class_name(class_name: str) -> str:
    return str(class_name).replace("_", " ")


def infer_legacy_record_type(row: pd.Series) -> str:
    """Conservatively label old rows; never infer field observations from IDs alone."""
    site_id = str(row.get("site_id", "")).strip().upper()
    plant_id = str(row.get("plant_id", "")).strip().upper()

    if "DEMO" in site_id or "DEMO" in plant_id:
        return "simulation"
    if "TEST" in site_id or "TEST" in plant_id:
        return "application_test"

    # These three IDs were the initial class-checking runs documented during app testing.
    known_initial_tests = {
        ("SITE-001", "MGR-001"),
        ("SITE-002", "MGR-002"),
        ("SITE-003", "MGR-003"),
    }
    if (site_id, plant_id) in known_initial_tests:
        return "application_test"

    return "unclassified"


def load_history() -> pd.DataFrame:
    """Load history and perform a one-time, backed-up record_type migration."""
    if not HISTORY_PATH.exists():
        return pd.DataFrame(columns=HISTORY_COLUMNS)

    try:
        history = pd.read_csv(HISTORY_PATH)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError) as exc:
        raise RuntimeError(f"Riwayat monitoring tidak dapat dibaca: {exc}") from exc

    original_columns = set(history.columns)
    for column in HISTORY_COLUMNS:
        if column not in history.columns:
            history[column] = pd.NA

    record_type_values = history["record_type"].astype("string")
    missing_type = record_type_values.isna() | record_type_values.str.strip().eq("").fillna(True)
    invalid_type = (~record_type_values.isin(RECORD_TYPE_LABELS)).fillna(False)
    needs_migration = (
        "record_type" not in original_columns
        or bool(missing_type.any())
        or bool(invalid_type.any())
    )

    if needs_migration:
        if not HISTORY_BACKUP_PATH.exists():
            shutil.copy2(HISTORY_PATH, HISTORY_BACKUP_PATH)

        for index in history.index[missing_type | invalid_type]:
            history.at[index, "record_type"] = infer_legacy_record_type(history.loc[index])

        # Preserve only the app's known schema and replace the CSV atomically.
        migrated = history[HISTORY_COLUMNS].copy()
        temp_path = HISTORY_PATH.with_name("monitoring_history_migrating.tmp")
        migrated.to_csv(temp_path, index=False)
        temp_path.replace(HISTORY_PATH)
        history = migrated

    history["record_type"] = history["record_type"].fillna("unclassified").astype(str)
    return history[HISTORY_COLUMNS]


def save_history_record(record: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    history = load_history()
    updated = pd.concat([history, pd.DataFrame([record])], ignore_index=True)
    updated[HISTORY_COLUMNS].to_csv(HISTORY_PATH, index=False)


def get_change_alerts(history: pd.DataFrame) -> pd.DataFrame:
    """Compare the two latest records for each type/site/plant combination."""
    alert_columns = [
        "record_type", "site_id", "plant_id", "previous_timestamp", "latest_timestamp",
        "previous_class", "latest_class", "latest_confidence",
    ]
    if history.empty:
        return pd.DataFrame(columns=alert_columns)

    ordered = history.copy()
    ordered["_parsed_timestamp"] = pd.to_datetime(
        ordered["timestamp"], errors="coerce", utc=True
    )
    ordered = ordered.dropna(subset=["_parsed_timestamp"])
    ordered = ordered.sort_values("_parsed_timestamp")

    alerts = []
    for (record_type, site_id, plant_id), rows in ordered.groupby(
        ["record_type", "site_id", "plant_id"], dropna=False
    ):
        if len(rows) < 2:
            continue

        previous = rows.iloc[-2]
        latest = rows.iloc[-1]
        previous_class = str(previous["predicted_class"])
        latest_class = str(latest["predicted_class"])

        if previous_class != latest_class:
            confidence = pd.to_numeric(
                pd.Series([latest["confidence"]]), errors="coerce"
            ).iloc[0]
            alerts.append(
                {
                    "record_type": str(record_type),
                    "site_id": str(site_id),
                    "plant_id": str(plant_id),
                    "previous_timestamp": str(previous["timestamp"]),
                    "latest_timestamp": str(latest["timestamp"]),
                    "previous_class": previous_class,
                    "latest_class": latest_class,
                    "latest_confidence": confidence,
                }
            )

    return pd.DataFrame(alerts, columns=alert_columns)


def format_percent(value: float) -> str:
    if pd.isna(value):
        return "-"
    percentage = float(value) * 100
    if 0 < percentage < 0.01:
        return "<0.01%"
    return f"{percentage:.2f}%"


def format_history_for_display(history: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "Waktu", "Jenis catatan", "ID lokasi", "ID bibit",
        "Nama foto", "Kategori visual", "Confidence",
    ]
    if history.empty:
        return pd.DataFrame(columns=columns)

    view = history.copy()
    view["predicted_class"] = view["predicted_class"].map(display_class_name)
    view["record_type"] = view["record_type"].map(
        lambda value: RECORD_TYPE_LABELS.get(str(value), RECORD_TYPE_LABELS["unclassified"])
    )
    confidence_values = pd.to_numeric(view["confidence"], errors="coerce")
    view["confidence"] = confidence_values.map(format_percent)
    return view.rename(
        columns={
            "timestamp": "Waktu",
            "record_type": "Jenis catatan",
            "site_id": "ID lokasi",
            "plant_id": "ID bibit",
            "image_filename": "Nama foto",
            "predicted_class": "Kategori visual",
            "confidence": "Confidence",
        }
    )[columns]


def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="grovyn-hero">
          <div class="eyebrow">Mangrove visual monitoring</div>
          <h1>{title}</h1>
          <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_data_scope_note() -> None:
    st.caption(
        "Catatan: aplikasi mengklasifikasikan kondisi visual daun berdasarkan tiga kelas dataset. "
        "Hasil bukan diagnosis kesehatan seluruh bibit atau prediksi survival rate. "
        "Pengamatan lapangan harus menggunakan foto dan identitas objek yang benar-benar berasal dari lokasi."
    )


def record_type_counts(history: pd.DataFrame) -> dict[str, int]:
    if history.empty:
        return {code: 0 for code in RECORD_TYPE_LABELS}
    counts = history["record_type"].value_counts().to_dict()
    return {code: int(counts.get(code, 0)) for code in RECORD_TYPE_LABELS}


# -----------------------------------------------------------------------------
# Load model and persisted monitoring data
# -----------------------------------------------------------------------------
try:
    model, class_names = load_model_and_classes()
except Exception as exc:
    st.error(f"Model belum dapat dimuat: {exc}")
    st.info(
        "Pastikan grovyn_leaf_classifier.keras dan class_names.json berada "
        "dalam folder yang sama dengan app.py."
    )
    st.stop()

try:
    history = load_history()
except Exception as exc:
    st.error(str(exc))
    st.stop()

alerts = get_change_alerts(history)
type_counts = record_type_counts(history)


# -----------------------------------------------------------------------------
# Sidebar navigation
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🌱 Grovyn AI")
    st.caption("Mangrove Seedling Visual Monitoring — MVP")
    st.divider()
    page = st.radio(
        "Navigasi",
        ["Dashboard", "Analisis Foto", "Riwayat Monitoring", "Alerts"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**Model eksperimen**")
    st.write("MobileNetV2 — 3 kelas visual daun")
    st.markdown("**Kategori yang dikenali**")
    st.write("• Healthy Leaves\n• Insect Hole Leaves\n• Yellow Leaves")
    st.divider()
    st.markdown(
        "<p class='section-note'>Versi MVP ini mengklasifikasikan foto daun. "
        "Hasilnya merupakan indikasi visual, bukan diagnosis kesehatan bibit "
        "atau bukti survival rate.</p>",
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Dashboard
# -----------------------------------------------------------------------------
if page == "Dashboard":
    render_hero(
        "🌿 Grovyn AI Dashboard",
        "Ringkasan pengamatan visual daun mangrove berdasarkan jenis catatan.",
    )
    st.subheader("Monitoring overview")

    total_records = len(history)
    field_count = type_counts["field_observation"]
    test_count = type_counts["application_test"]
    simulation_count = type_counts["simulation"]
    unclassified_count = type_counts["unclassified"]
    field_rows = history[history["record_type"] == "field_observation"]
    test_sim_rows = history[history["record_type"].isin(["application_test", "simulation"])]

    metric_cols = st.columns(4)
    metric_cols[0].metric("Total catatan", f"{total_records}")
    metric_cols[1].metric("Pengamatan lapangan", f"{field_count}")
    metric_cols[2].metric("Pengujian aplikasi", f"{test_count}")
    metric_cols[3].metric("Simulasi monitoring", f"{simulation_count}")

    if unclassified_count:
        st.info(
            f"Ada {unclassified_count} catatan lama yang belum dapat dipastikan jenisnya. "
            "Catatan tersebut tidak dihitung sebagai pengamatan lapangan."
        )

    if field_count == 0:
        st.warning(
            "Belum ada pengamatan lapangan yang tercatat. Angka pengujian dan simulasi "
            "di bawah ini bukan data observasi mangrove di lokasi."
        )

    st.caption(
        "Jenis catatan dipilih saat analisis. Data lama dikategorikan berdasarkan ID dan "
        "riwayat pengujian yang diketahui; data yang meragukan diberi label Belum dikategorikan."
    )

    st.divider()
    left, right = st.columns([1, 1.15], gap="large")

    with left:
        st.subheader("Distribusi kategori visual")
        if history.empty:
            st.info("Distribusi kategori akan muncul setelah ada catatan.")
        else:
            category_frame = history.copy()
            category_frame["Kategori"] = category_frame["predicted_class"].map(display_class_name)
            category_frame["Jenis catatan"] = category_frame["record_type"].map(
                lambda value: RECORD_TYPE_LABELS.get(str(value), RECORD_TYPE_LABELS["unclassified"])
            )
            distribution = pd.crosstab(category_frame["Kategori"], category_frame["Jenis catatan"])
            expected_categories = ["Healthy Leaves", "Insect Hole Leaves", "Yellow Leaves"]
            distribution = distribution.reindex(expected_categories, fill_value=0)
            st.bar_chart(distribution, horizontal=True)
            st.caption("Setiap kolom menunjukkan jenis catatan yang berbeda; data demo tidak dicampur sebagai data lapangan.")

    with right:
        st.subheader("Perubahan kategori terbaru")
        if alerts.empty:
            st.success("Belum ada perubahan kategori pada dua catatan terakhir per jenis data dan ID bibit.")
        else:
            for _, alert in alerts.sort_values("latest_timestamp", ascending=False).head(3).iterrows():
                label = RECORD_TYPE_LABELS.get(alert["record_type"], "Belum dikategorikan")
                st.warning(
                    f"{alert['plant_id']} · {alert['site_id']} · {label}\n\n"
                    f"{display_class_name(alert['previous_class'])} → "
                    f"{display_class_name(alert['latest_class'])}"
                )
            if len(alerts) > 3:
                st.caption(f"Ada {len(alerts) - 3} alert lainnya. Buka menu Alerts untuk melihat semuanya.")

    st.divider()
    st.subheader("Catatan terbaru")
    if history.empty:
        st.info("Belum ada riwayat monitoring.")
    else:
        recent = history.copy()
        recent["_parsed_timestamp"] = pd.to_datetime(
            recent["timestamp"], errors="coerce", utc=True
        )
        recent = recent.sort_values("_parsed_timestamp", ascending=False).drop(
            columns=["_parsed_timestamp"]
        )
        st.dataframe(
            format_history_for_display(recent.head(5)),
            use_container_width=True,
            hide_index=True,
        )

    render_data_scope_note()


# -----------------------------------------------------------------------------
# Image analysis
# -----------------------------------------------------------------------------
elif page == "Analisis Foto":
    render_hero(
        "🔎 Analisis Foto Daun",
        "Unggah satu foto daun mangrove untuk mendapatkan klasifikasi visual dari MobileNetV2.",
    )
    st.write("Masukkan identitas lokasi dan bibit, pilih jenis catatan, lalu unggah satu foto daun mangrove.")

    left, right = st.columns([1, 1.15], gap="large")
    with left:
        with st.form("analysis_form", clear_on_submit=False):
            site_id = st.text_input("ID lokasi / site", placeholder="Contoh: SITE-001")
            plant_id = st.text_input("ID bibit", placeholder="Contoh: MGR-001")
            record_type_label = st.selectbox(
                "Jenis catatan",
                ANALYSIS_RECORD_OPTIONS,
                index=0,
                help=(
                    "Pilih Pengujian aplikasi atau Simulasi monitoring untuk uji coba. "
                    "Pilih Pengamatan lapangan hanya untuk foto yang benar-benar diambil dari lokasi."
                ),
            )
            uploaded_image = st.file_uploader(
                "Upload foto daun",
                type=["jpg", "jpeg", "png"],
                help="Format yang diterima: JPG, JPEG, PNG. Gunakan foto daun yang terlihat jelas.",
            )
            submitted = st.form_submit_button(
                "🔍 Analisis dengan Grovyn AI", use_container_width=True
            )

    with right:
        if uploaded_image is not None:
            try:
                preview = ImageOps.exif_transpose(
                    Image.open(io.BytesIO(uploaded_image.getvalue()))
                ).convert("RGB")
                st.image(preview, caption="Foto yang akan dianalisis", use_container_width=True)
            except (UnidentifiedImageError, OSError, ValueError):
                st.warning("File gambar tidak dapat dibaca. Coba unggah gambar JPG atau PNG lain.")
        else:
            st.info("Pratinjau foto akan muncul di sini setelah kamu memilih gambar.")

    if submitted:
        if not site_id.strip() or not plant_id.strip():
            st.warning("Isi ID lokasi dan ID bibit terlebih dahulu.")
        elif uploaded_image is None:
            st.warning("Unggah foto daun terlebih dahulu.")
        else:
            try:
                image_for_model = Image.open(io.BytesIO(uploaded_image.getvalue()))
                batch = prepare_image(image_for_model)
                with st.spinner("AI sedang menganalisis foto..."):
                    probabilities = model.predict(batch, verbose=0)[0]

                predicted_index = int(np.argmax(probabilities))
                predicted_class = class_names[predicted_index]
                confidence = float(probabilities[predicted_index])
                timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
                record_type = RECORD_TYPE_CODES[record_type_label]

                record = {
                    "timestamp": timestamp,
                    "site_id": site_id.strip(),
                    "plant_id": plant_id.strip(),
                    "image_filename": uploaded_image.name,
                    "predicted_class": predicted_class,
                    "confidence": round(confidence, 6),
                    "record_type": record_type,
                }
                save_history_record(record)
                st.session_state["latest_result"] = record
                st.session_state["latest_probabilities"] = {
                    class_names[i]: float(probabilities[i])
                    for i in range(len(class_names))
                }
                st.success(
                    f"Analisis selesai. Hasil disimpan sebagai: {record_type_label}."
                )
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                st.error(f"Foto tidak dapat diproses. Pastikan file JPG atau PNG valid. Detail: {exc}")
            except Exception as exc:
                st.error(f"Analisis gagal dilakukan: {exc}")

    if "latest_result" in st.session_state:
        result = st.session_state["latest_result"]
        probs = st.session_state.get("latest_probabilities", {})
        st.divider()
        st.subheader("Hasil analisis terakhir di sesi ini")
        type_label = RECORD_TYPE_LABELS.get(result.get("record_type", "unclassified"), "Belum dikategorikan")
        st.caption(f"Jenis catatan: {type_label}")
        result_col, confidence_col = st.columns(2)
        result_col.metric(
            "Prediksi kondisi visual", display_class_name(result["predicted_class"])
        )
        confidence_col.metric("Model confidence", format_percent(result["confidence"]))
        st.caption(
            "Confidence adalah skor model terhadap kelas prediksi, bukan probabilitas "
            "bahwa bibit sehat atau akan bertahan hidup."
        )
        if result["predicted_class"] == "Healthy_Leaves":
            st.success("Pada foto ini, model mengklasifikasikan daun ke kategori Healthy Leaves.")
        else:
            st.warning(
                "Hasil menunjukkan kategori visual yang perlu ditinjau. "
                "Lakukan pemeriksaan langsung dan catat kondisi lingkungan di lokasi."
            )
        st.markdown("**Skor tiap kategori**")
        for name, score in probs.items():
            st.write(f"{display_class_name(name)} — {format_percent(score)}")
            st.progress(float(score))

    render_data_scope_note()


# -----------------------------------------------------------------------------
# Monitoring history
# -----------------------------------------------------------------------------
elif page == "Riwayat Monitoring":
    render_hero(
        "📋 Riwayat Monitoring",
        "Lihat, telusuri, dan unduh catatan berdasarkan jenis data, lokasi, dan bibit.",
    )
    history = load_history()
    if history.empty:
        st.info("Belum ada riwayat monitoring. Lakukan analisis foto terlebih dahulu.")
    else:
        filter_col1, filter_col2, filter_col3 = st.columns(3)
        type_options = ["Semua jenis catatan"] + [
            RECORD_TYPE_LABELS[code] for code in ANALYSIS_RECORD_TYPE_CODES
        ] + [RECORD_TYPE_LABELS["unclassified"]]
        site_options = ["Semua lokasi"] + sorted(history["site_id"].dropna().astype(str).unique().tolist())
        plant_options = ["Semua bibit"] + sorted(history["plant_id"].dropna().astype(str).unique().tolist())
        selected_type = filter_col1.selectbox("Filter jenis catatan", type_options)
        selected_site = filter_col2.selectbox("Filter ID lokasi", site_options)
        selected_plant = filter_col3.selectbox("Filter ID bibit", plant_options)

        filtered = history.copy()
        if selected_type != "Semua jenis catatan":
            selected_code = RECORD_TYPE_CODES.get(selected_type, "unclassified")
            filtered = filtered[filtered["record_type"] == selected_code]
        if selected_site != "Semua lokasi":
            filtered = filtered[filtered["site_id"].astype(str) == selected_site]
        if selected_plant != "Semua bibit":
            filtered = filtered[filtered["plant_id"].astype(str) == selected_plant]

        st.caption(f"Menampilkan {len(filtered)} dari {len(history)} catatan.")
        st.dataframe(
            format_history_for_display(filtered),
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "⬇️ Unduh CSV sesuai filter",
            data=filtered[HISTORY_COLUMNS].to_csv(index=False).encode("utf-8"),
            file_name="grovyn_monitoring_history_filtered.csv",
            mime="text/csv",
        )

        field_rows = history[history["record_type"] == "field_observation"]
        test_rows = history[history["record_type"] == "application_test"]
        simulation_rows = history[history["record_type"] == "simulation"]
        export_col1, export_col2, export_col3 = st.columns(3)
        export_col1.download_button(
            "Unduh pengamatan lapangan",
            data=field_rows[HISTORY_COLUMNS].to_csv(index=False).encode("utf-8"),
            file_name="grovyn_field_observations.csv",
            mime="text/csv",
            disabled=field_rows.empty,
            use_container_width=True,
        )
        export_col2.download_button(
            "Unduh pengujian aplikasi",
            data=test_rows[HISTORY_COLUMNS].to_csv(index=False).encode("utf-8"),
            file_name="grovyn_application_tests.csv",
            mime="text/csv",
            disabled=test_rows.empty,
            use_container_width=True,
        )
        export_col3.download_button(
            "Unduh simulasi monitoring",
            data=simulation_rows[HISTORY_COLUMNS].to_csv(index=False).encode("utf-8"),
            file_name="grovyn_monitoring_simulations.csv",
            mime="text/csv",
            disabled=simulation_rows.empty,
            use_container_width=True,
        )

    render_data_scope_note()


# -----------------------------------------------------------------------------
# Alerts
# -----------------------------------------------------------------------------
elif page == "Alerts":
    render_hero(
        "🔔 Monitoring Alerts",
        "Perubahan kategori visual berdasarkan dua pengamatan terakhir untuk setiap jenis catatan, lokasi, dan bibit.",
    )
    history = load_history()
    alerts = get_change_alerts(history)

    if alerts.empty:
        st.success("Belum ada perubahan kategori visual pada dua pengamatan terakhir untuk setiap ID bibit.")
    else:
        alert_types = ["Semua jenis catatan"] + sorted(
            alerts["record_type"].dropna().astype(str).unique().tolist()
        )
        selected_alert_type = st.selectbox("Filter jenis catatan", alert_types)
        if selected_alert_type != "Semua jenis catatan":
            alerts = alerts[alerts["record_type"] == selected_alert_type]

        if alerts.empty:
            st.info("Tidak ada alert untuk jenis catatan yang dipilih.")
        else:
            st.warning(f"Terdapat {len(alerts)} perubahan kategori visual yang perlu ditinjau pada kelompok data ini.")
            for _, alert in alerts.sort_values("latest_timestamp", ascending=False).iterrows():
                with st.container(border=True):
                    type_label = RECORD_TYPE_LABELS.get(alert["record_type"], "Belum dikategorikan")
                    st.caption(f"Jenis catatan: {type_label}")
                    st.markdown(f"**ID bibit:** {alert['plant_id']}  ")
                    st.markdown(f"**ID lokasi:** {alert['site_id']}")
                    st.markdown(
                        f"{display_class_name(alert['previous_class'])} → "
                        f"**{display_class_name(alert['latest_class'])}**"
                    )
                    st.caption(f"Pengamatan sebelumnya: {alert['previous_timestamp']}")
                    st.caption(f"Pengamatan terbaru: {alert['latest_timestamp']}")
                    if pd.notna(alert["latest_confidence"]):
                        st.caption(f"Confidence pengamatan terbaru: {format_percent(alert['latest_confidence'])}")
                    st.info(
                        "Periksa foto dan kondisi bibit secara langsung. "
                        "Perubahan label bukan diagnosis kesehatan bibit."
                    )

    render_data_scope_note()
