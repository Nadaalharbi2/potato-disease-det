
import streamlit as st
import numpy as np
import cv2
from PIL import Image
from ultralytics import YOLO

st.set_page_config(
    page_title="فحص أوراق البطاطس بالذكاء الاصطناعي",
    layout="wide"
)

st.title("🌱 منظومة الفحص الذكي لأوراق البطاطس")
st.caption("نموذج بحثي تجريبي باستخدام YOLOv8n وHSV")
st.info(
    "النتائج تقديرات آلية، ولا تؤكد وجود مسبب مرضي "
    "أو سلامة الورقة بشكل قطعي."
)

@st.cache_resource
def load_model():
    return YOLO("best.pt")

try:
    model = load_model()
except Exception as e:
    st.error(f"تعذر تحميل النموذج: {e}")
    st.stop()

st.sidebar.header("إعدادات الفحص")

conf_threshold = st.sidebar.slider(
    "الحد الأدنى لعرض الكشف",
    0.05, 0.95, 0.25, 0.05
)

review_threshold = st.sidebar.slider(
    "عتبة المراجعة التجريبية",
    0.30, 0.95, 0.60, 0.05
)

st.sidebar.caption(
    "عتبة المراجعة مؤقتة، ويجب معايرتها "
    "باستخدام بيانات التحقق."
)

st.sidebar.write("الفئات:", model.names)

uploads = st.file_uploader(
    "ارفعي صور أوراق البطاطس",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

def estimate_damage(image_rgb, box):
    """تقدير تجريبي لتغير اللون داخل مربع الكشف."""
    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = map(int, box)

    x1 = max(0, min(x1, w))
    x2 = max(0, min(x2, w))
    y1 = max(0, min(y1, h))
    y2 = max(0, min(y2, h))

    if x2 <= x1 or y2 <= y1:
        return None

    roi = image_rgb[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)

    leaf_mask = cv2.inRange(
        hsv,
        np.array([10, 30, 20]),
        np.array([90, 255, 255])
    )

    damage_mask = cv2.inRange(
        hsv,
        np.array([10, 40, 20]),
        np.array([30, 255, 180])
    )

    # منع احتساب بكسلات خارج القناع المرشح
    damage_mask = cv2.bitwise_and(
        damage_mask, leaf_mask
    )

    leaf_area = cv2.countNonZero(leaf_mask)

    if leaf_area == 0:
        return None

    damaged_area = cv2.countNonZero(damage_mask)

    return 100 * damaged_area / leaf_area


if uploads:
    for index, upload in enumerate(uploads, 1):
        st.divider()
        st.subheader(f"فحص الصورة رقم {index}")

        image = Image.open(upload).convert("RGB")
        rgb = np.array(image)

        result = model.predict(
            source=rgb,
            conf=conf_threshold,
            imgsz=640,
            verbose=False
        )[0]

        left, right = st.columns(2)

        with left:
            st.image(
                image,
                caption="الصورة الأصلية",
                use_container_width=True
            )

        with right:
            plotted = cv2.cvtColor(
                result.plot(), cv2.COLOR_BGR2RGB
            )
            st.image(
                plotted,
                caption="تنبؤ النموذج",
                use_container_width=True
            )

        detections = []

        for box in result.boxes:
            class_id = int(box.cls.item())
            confidence = float(box.conf.item())
            name = str(model.names[class_id]).lower()

            detections.append({
                "label": name,
                "confidence": confidence,
                "box": box.xyxy[0].tolist()
            })

        if not detections:
            st.warning(
                "لم يكتشف النموذج ورقة بالحد الحالي. "
                "النتيجة غير حاسمة."
            )
            continue

        # في الصور متعددة الأوراق، نعرض كل كشف
        # ولا نعتبر اختيار الأعلى تشخيصًا للصورة كاملة.
        for j, detection in enumerate(detections, 1):
            label = detection["label"]
            confidence = detection["confidence"]

            st.write(
                f"**الكشف {j}: {label}** "
                f"— الثقة: {confidence:.1%}"
            )

            if confidence < review_threshold:
                st.warning(
                    "درجة الثقة منخفضة وفق عتبة "
                    "المراجعة التجريبية. تحتاج النتيجة "
                    "إلى فحص إضافي."
                )
            elif label == "infection":
                st.error(
                    "اكتشف النموذج علامات اشتباه "
                    "بإصابة أو ضرر مرئي."
                )
            elif label == "healthy":
                st.success(
                    "لم يكتشف النموذج إصابة في "
                    "هذا الكشف، ولا يضمن ذلك سلامة الورقة."
                )
            else:
                st.warning("فئة غير معروفة.")

            if label == "infection":
                severity = estimate_damage(
                    rgb, detection["box"]
                )

                if severity is None:
                    st.warning(
                        "تعذر حساب نسبة تغير اللون."
                    )
                else:
                    st.metric(
                        "نسبة تغير اللون التجريبية",
                        f"{severity:.2f}%"
                    )

                    if severity < 15:
                        tier = "Tier 1"
                    elif severity <= 35:
                        tier = "Tier 2"
                    else:
                        tier = "Tier 3"

                    st.caption(
                        f"{tier} — تصنيف بحثي أولي "
                        "وليس توصية زراعية معتمدة."
                    )

st.divider()
st.caption(
    "تطوير بحثي ضمن مشروع الكشف عن أمراض "
    "أوراق البطاطس وتقدير الضرر المرئي."
)
