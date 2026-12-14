"""
TireCheck AI — Streamlit-приложение для экспресс-оценки износа шин.

Модель: YOLOv8-cls (nano), обучена на датасете Tire Texture Image Recognition
+ 95 фото лысых (стёртых) шин в классе брака. 2 класса: normal / cracked.

Класс брака покрывает ОБА дефекта:
  * трещины и расслоение протектора;
  * полностью стёртый (лысый) протектор без рисунка — раньше такую шину
    модель ошибочно относила к normal.

Запуск:
    venv\\Scripts\\python.exe -m streamlit run app.py
"""

from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image
from ultralytics import YOLO

# --------------------------- НАСТРОЙКИ ---------------------------
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "best.pt"
SAMPLES = ROOT / "samples"

IMGSZ = 448                      # разрешение, на котором обучалась модель
ACCURACY = "96.89"               # без знака % — он добавляется при выводе
ARCH = "YOLOv8n-cls"

NORMAL_KEY = "normal"
CRACKED_KEY = "cracked"

LABELS = {
    NORMAL_KEY: "Нормальный протектор",
    CRACKED_KEY: "Критический износ (лысая / трещины)",
}
# -----------------------------------------------------------------

GREEN = "#00E676"
RED = "#FF1744"
GREEN_TEXT = "#06280F"
RED_TEXT = "#FFFFFF"

st.set_page_config(
    page_title="TireCheck AI",
    page_icon="🚗",
    layout="centered",
    initial_sidebar_state="expanded",
)


# --------------------------- КЭШ МОДЕЛИ ---------------------------
# Ключ кэша ОБЯЗАН зависеть от файла весов. Иначе при hot-reload
# (Streamlit Cloud обновляет app.py, не перезапуская процесс) функция
# load_model() не меняется текстуально, @st.cache_resource возвращает
# ПРЕЖНЮЮ модель — и сайт считает уже новым интерфейсом со старыми весами.
@st.cache_resource(show_spinner="Загрузка модели…")
def _load_model(weights_tag: str) -> YOLO:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Не найден файл весов: {MODEL_PATH}")
    return YOLO(str(MODEL_PATH))


def load_model() -> YOLO:
    st_ = MODEL_PATH.stat()
    return _load_model(f"{st_.st_size}:{st_.st_mtime_ns}")


@st.cache_data(show_spinner=False)
def read_bytes(path: str) -> bytes:
    return Path(path).read_bytes()


def predict(data: bytes) -> tuple[dict[str, float], str, Image.Image]:
    """Возвращает {класс: вероятность}, имя класса с макс. вероятностью и картинку."""
    img = Image.open(BytesIO(data)).convert("RGB")
    result = load_model().predict(img, imgsz=IMGSZ, verbose=False)[0]

    probs: dict[str, float] = {}
    for idx, name in result.names.items():
        probs[name] = float(result.probs.data[idx]) * 100.0

    top = result.names[result.probs.top1]
    return probs, top, img


# --------------------------- САЙДБАР ---------------------------
with st.sidebar:
    st.markdown("## 🚗 TireCheck AI")
    st.caption("Экспресс-оценка износа шин")

    st.markdown("### 📊 О модели")
    st.markdown(
        f"""
        | Параметр | Значение |
        |---|---|
        | **Точность** | **{ACCURACY}%** |
        | Архитектура | {ARCH} |
        | Разрешение входа | {IMGSZ}×{IMGSZ} |
        | Классов | 2 |
        | Датасет | 1123 фото |
        """
    )
    st.caption(
        "Датасет: Tire Texture Image Recognition (Kaggle, CC0) + "
        "95 фото лысых шин. Валидация — стратифицированный сплит 80/20."
    )

    st.markdown("### ⚡ Быстрый тест")
    st.caption("Один клик — и результат на экране")

    # Кнопки идут вертикально, а не в 3 колонки: в узком сайдбаре
    # третья колонка обрезала подписи до «Н...», «Б...», «Л...».
    if st.button("🟢 Норма", use_container_width=True):
        st.session_state["mode"] = "🧪 Готовый пример"
        st.session_state["sample"] = NORMAL_KEY
        st.session_state["sample_file"] = NORMAL_KEY
    if st.button("🔴 Брак (трещины)", use_container_width=True):
        st.session_state["mode"] = "🧪 Готовый пример"
        st.session_state["sample"] = CRACKED_KEY
        st.session_state["sample_file"] = CRACKED_KEY
    if st.button("🟡 Лысая", use_container_width=True):
        st.session_state["mode"] = "🧪 Готовый пример"
        st.session_state["sample"] = CRACKED_KEY
        st.session_state["sample_file"] = "lysaya"

    st.divider()
    st.caption("Съёмка: держите камеру параллельно протектору при хорошем освещении.")


# --------------------------- ШАПКА ---------------------------
st.title("🚗 TireCheck AI")
st.markdown("**Экспресс-оценка износа автомобильных шин**")
st.divider()


# --------------------------- ИСТОЧНИК ФОТО ---------------------------
if "mode" not in st.session_state:
    st.session_state["mode"] = "📁 Загрузить фото"
if "sample" not in st.session_state:
    st.session_state["sample"] = NORMAL_KEY
if "sample_file" not in st.session_state:
    st.session_state["sample_file"] = NORMAL_KEY

st.markdown("### 📸 Шаг 1. Добавьте фото шины")

mode = st.radio(
    "Способ проверки",
    options=["📁 Загрузить фото", "📷 Снять с камеры", "🧪 Готовый пример"],
    key="mode",
    horizontal=True,
)

data: bytes | None = None

if mode == "📁 Загрузить фото":
    uploaded = st.file_uploader(
        "Перетащите фото или нажмите «Browse»",
        type=["jpg", "jpeg", "png", "webp"],
        help="Поддерживаются JPG, PNG, WEBP",
    )
    if uploaded is not None:
        data = uploaded.getvalue()
        st.caption(f"Файл: `{uploaded.name}` · {uploaded.size / 1024:.0f} КБ")

elif mode == "📷 Снять с камеры":
    shot = st.camera_input("Сфотографируйте шину")
    if shot is not None:
        data = shot.getvalue()

else:
    sample_path = SAMPLES / f"{st.session_state['sample_file']}.jpg"
    if sample_path.exists():
        data = read_bytes(str(sample_path))
        st.caption(f"Пример: `{sample_path.name}`")
    else:
        st.warning(f"Не найден пример: {sample_path}")


# --------------------------- РЕЗУЛЬТАТ ---------------------------
st.markdown("### 🎯 Шаг 2. Результат")

if data is None:
    st.info("👆 Добавьте фото одним из трёх способов выше — результат появится здесь.")
    st.stop()

try:
    probs, top, img = predict(data)
except Exception as exc:  # noqa: BLE001
    st.error(f"Не удалось обработать изображение: {exc}")
    st.stop()

p_normal = probs.get(NORMAL_KEY, 0.0)
p_cracked = probs.get(CRACKED_KEY, 0.0)
is_normal = top == NORMAL_KEY

# --- картинка + вердикт рядом ---
left, right = st.columns([1, 1], gap="large")

with left:
    st.markdown("**Исходное фото**")
    st.image(img, use_container_width=True)

with right:
    st.markdown("**Вероятности классов**")

    st.markdown(f"**{LABELS[NORMAL_KEY]}**")
    st.progress(int(round(p_normal)), text=f"{p_normal:.1f}%")

    st.markdown(f"**{LABELS[CRACKED_KEY]}**")
    st.progress(int(round(p_cracked)), text=f"{p_cracked:.1f}%")

    st.caption(
        f"Уверенность модели: **{max(p_normal, p_cracked):.1f}%** · "
        f"вход {IMGSZ}×{IMGSZ}"
    )

st.markdown("")

# --- плашка-вердикт ---
if is_normal:
    st.markdown(
        f"""
        <div style="background:{GREEN}; color:{GREEN_TEXT}; padding:22px 26px;
                    border-radius:14px; margin:6px 0 14px 0;">
            <div style="font-size:30px; font-weight:700; line-height:1.2;">
                ✅ Эксплуатация безопасна
            </div>
            <div style="font-size:17px; margin-top:8px;">
                Состояние шины в норме: {LABELS[NORMAL_KEY].lower()} — {p_normal:.1f}%.
            </div>
            <div style="font-size:15px; margin-top:10px; opacity:0.9;">
                💡 Рекомендация: регулярно проверяйте давление в шинах
                (холодную шину, раз в 2 недели) и следите за рисунком протектора.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        f"""
        <div style="background:{RED}; color:{RED_TEXT}; padding:22px 26px;
                    border-radius:14px; margin:6px 0 14px 0;">
            <div style="font-size:30px; font-weight:700; line-height:1.2;">
                🚨 Требуется замена шины!
            </div>
            <div style="font-size:17px; margin-top:8px;">
                Обнаружен критический износ (лысая / трещины) — {p_cracked:.1f}%.
            </div>
            <div style="font-size:15px; margin-top:10px;">
                ⚠️ Опасно: на мокрой дороге возрастает риск <b>аквапланирования</b>,
                а тормозной путь <b>увеличивается</b>. Не эксплуатируйте шину —
                замените её в ближайшее время.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div style="background:#FFF3F3; border-left:5px solid #FF1744;
                    padding:14px 18px; border-radius:8px; font-size:15px;
                    color:#1F1F1F;">
            <b>Что проверить ещё:</b> глубина протектора (минимум 1,6 мм),
            неравномерный износ, повреждения боковины, дату производства шины (DOT).
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()
st.caption(
    f"Модель {ARCH} · точность {ACCURACY}% на валидации · "
    "не является официальным диагностическим заключением."
)
