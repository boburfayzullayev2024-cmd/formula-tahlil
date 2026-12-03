"""
FormulaTahlil - Multimodal LLM asosida tasvirdagi matematik formulalarni tahlil qilish tizimi
Texnologiyalar: Python, Streamlit, OpenCV, Google Gemini API
"""
import io
import json
import time
import csv
from datetime import datetime

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

try:  # iPhone/Samsung HEIC rasmlari uchun
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

from google import genai
from google.genai import types

# ---------------------------------------------------------------
# 1. Sozlamalar
# ---------------------------------------------------------------
st.set_page_config(page_title="FormulaTahlil", page_icon="🧮", layout="wide")

MODELLAR = ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.8-flash"]

SYSTEM_PROMPT = (
    "Sen matematik formulalarni tanuvchi va tushuntiruvchi yordamchisan. Foydalanuvchi qo'lda yozilgan, "
    "darslikdan olingan yoki ekrandagi formula tasvirini yuboradi.\n"
    "Qoidalar:\n"
    "- Formulani LaTeX ko'rinishida aniq yoz va uni alohida qatorda $$ ... $$ belgilari ichiga ol.\n"
    "- Faqat tasvirda ko'rinib turgan belgilarni yoz, o'zingdan qo'shma va formulani o'zgartirma.\n"
    "- Biror belgi aniq o'qilmasa, uni [?] bilan belgilab, qaysi belgi ekanini taxminingni alohida ayt.\n"
    "- Tushuntirishni o'zbek tilida (lotin yozuvida), sodda va tartibli yoz.\n"
    "- Agar tasvirda matematik ifoda bo'lmasa, buni ochiq ayt."
)

PROMPTLAR = {
    "LaTeX ga o'tkazish": (
        "Tasvirdagi barcha matematik ifodalarni LaTeX ko'rinishiga o'tkaz. Har bir ifodani alohida "
        "$$ ... $$ ichida yoz. Boshqa izoh berma."
    ),
    "To'liq tahlil": (
        "Tasvirdagi formulani tahlil qil va javobni quyidagi tartibda ber:\n"
        "1) LaTeX ko'rinishi ($$ ... $$ ichida)\n"
        "2) Formula nomi va qaysi sohaga tegishli\n"
        "3) Har bir belgining ma'nosi\n"
        "4) Formula nimani ifodalaydi (sodda tushuntirish)\n"
        "5) Qo'llanilishiga bitta qisqa misol"
    ),
    "Belgilarni izohlash": (
        "Formuladagi har bir o'zgaruvchi, konstanta va amal belgisini ro'yxat qilib yoz va "
        "ma'nosini qisqa tushuntir. Boshida formulani $$ ... $$ ichida ber."
    ),
    "Soddalashtirish / yechish": (
        "Formulani $$ ... $$ ichida yoz. Agar u tenglama yoki ifoda bo'lsa, uni bosqichma-bosqich "
        "soddalashtir yoki yech, har bir qadamni LaTeX bilan ko'rsat."
    ),
    "O'zim yozaman": "",
}


def api_kalitini_olish():
    """Kalit kod ichida saqlanmaydi: avval Streamlit Secrets, bo'lmasa foydalanuvchi kiritadi."""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return st.sidebar.text_input("Gemini API kaliti", type="password",
                                 help="Kalit faqat shu sessiyada ishlatiladi va saqlanmaydi.")


# ---------------------------------------------------------------
# 2. OpenCV bilan tasvirni qayta ishlash
# ---------------------------------------------------------------
def pil_to_cv(img):
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def cv_to_pil(arr):
    if arr.ndim == 2:
        return Image.fromarray(arr)
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def olcham_ozgartirish(img, max_tomon):
    h, w = img.shape[:2]
    k = max_tomon / max(h, w)
    if k >= 1:
        return img
    return cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)


def shovqin_qoshish(img, kuch):
    shovqin = np.random.normal(0, kuch, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + shovqin, 0, 255).astype(np.uint8)


def shovqinni_kamaytirish(img):
    if img.ndim == 2:
        return cv2.fastNlMeansDenoising(img, None, 10, 7, 21)
    return cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)


def kontrast_clahe(img):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    if img.ndim == 2:
        return clahe.apply(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)


def yorqinlik_kontrast(img, alpha, beta):
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)


def keskinlashtirish(img):
    yadro = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    return cv2.filter2D(img, -1, yadro)


def binarlash(img):
    """Formula uchun eng muhim qadam: fonni oq, yozuvni qora qiladi (adaptiv chegara)."""
    kul = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.adaptiveThreshold(kul, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15)


def qiyalikni_tuzatish(img):
    """Qiyshiq rasmga olingan formulani to'g'rilaydi (minAreaRect asosida)."""
    kul = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(kul, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    nuqtalar = np.column_stack(np.where(bw > 0))
    if len(nuqtalar) < 50:
        return img, 0.0
    burchak = cv2.minAreaRect(nuqtalar[:, ::-1].astype(np.float32))[-1]
    if burchak > 45:
        burchak -= 90
    if abs(burchak) < 0.5 or abs(burchak) > 20:
        return img, 0.0
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), burchak, 1.0)
    fon = 255 if img.ndim == 2 else (255, 255, 255)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=fon), burchak


def qayta_ishlash(img, s):
    """Sozlamalar (s) bo'yicha qayta ishlash qadamlarini ketma-ket bajaradi."""
    qadamlar = []
    if s["max_tomon"]:
        img = olcham_ozgartirish(img, s["max_tomon"]); qadamlar.append(f"o'lcham <= {s['max_tomon']}px")
    if s["shovqin"] > 0:
        img = shovqin_qoshish(img, s["shovqin"]); qadamlar.append(f"Gauss shovqini (sigma={s['shovqin']})")
    if s["kulrang"]:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); qadamlar.append("kulrang")
    if s["denoise"]:
        img = shovqinni_kamaytirish(img); qadamlar.append("shovqinni kamaytirish")
    if s["alpha"] != 1.0 or s["beta"] != 0:
        img = yorqinlik_kontrast(img, s["alpha"], s["beta"]); qadamlar.append(f"kontrast x{s['alpha']}, yorqinlik {s['beta']:+d}")
    if s["clahe"]:
        img = kontrast_clahe(img); qadamlar.append("CLAHE")
    if s["keskin"]:
        img = keskinlashtirish(img); qadamlar.append("keskinlashtirish")
    if s.get("qiyalik"):
        img, burchak = qiyalikni_tuzatish(img)
        qadamlar.append(f"qiyalikni tuzatish ({burchak:+.1f}°)")
    if s.get("binar"):
        img = binarlash(img); qadamlar.append("binarlash (adaptiv)")
    return img, qadamlar


# ---------------------------------------------------------------
# 3. Gemini bilan ishlash
# ---------------------------------------------------------------
def gemini_tahlil(client, model, rasm, prompt, harorat):
    """Model band bo'lsa (503/429), qayta urinadi va zaxira modelga o'tadi.
    Qaytaradi: (javob matni, vaqt, ishlatilgan model)."""
    navbat = [model] + [m for m in MODELLAR if m != model]
    oxirgi_xato = None
    bosh = time.time()
    for m in navbat:
        for urinish in range(2):
            try:
                javob = client.models.generate_content(
                    model=m,
                    contents=[rasm, prompt],
                    config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=harorat),
                )
                return natijani_tozalash(javob.text or ""), time.time() - bosh, m
            except Exception as e:
                oxirgi_xato = e
                matn = str(e)
                if any(k in matn for k in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "overloaded")):
                    time.sleep(2 + urinish * 3)
                    continue
                if "404" in matn or "NOT_FOUND" in matn:
                    break  # bu model mavjud emas - keyingisiga o'tamiz
                raise
    raise oxirgi_xato


def natijani_tozalash(matn):
    """Model javobini qayta ishlash: ortiqcha bo'sh qatorlarni olib tashlash."""
    qatorlar = [q.rstrip() for q in matn.strip().splitlines()]
    toza, oldingi_bosh = [], False
    for q in qatorlar:
        if not q and oldingi_bosh:
            continue
        toza.append(q); oldingi_bosh = not q
    return "\n".join(toza)


def latex_ajratish(matn):
    """Javobdagi $$ ... $$ bloklarini topadi (interfeysda formula ko'rinishida chiqarish uchun)."""
    import re
    return [f.strip() for f in re.findall(r"\$\$(.+?)\$\$", matn, flags=re.S) if f.strip()]


def pil_png_bytes(img):
    buf = io.BytesIO(); img.save(buf, format="PNG"); return buf.getvalue()


# ---------------------------------------------------------------
# 4. Interfeys
# ---------------------------------------------------------------
st.title("🧮 FormulaTahlil")
st.caption("Multimodal LLM (Google Gemini) va OpenCV asosida tasvirdagi matematik formulalarni matnga aylantirish va tushuntirish tizimi")

if "tarix" not in st.session_state:
    st.session_state.tarix = []

kalit = api_kalitini_olish()
st.sidebar.header("⚙️ Model")
model = st.sidebar.selectbox("Gemini modeli", MODELLAR)
harorat = st.sidebar.slider("Temperature", 0.0, 1.0, 0.1, 0.1)

st.sidebar.header("🧪 OpenCV qayta ishlash")
s = {
    "max_tomon": st.sidebar.select_slider("Maksimal o'lcham (px)", [0, 256, 512, 768, 1024, 1600], value=1024,
                                          help="0 - o'lcham o'zgartirilmaydi"),
    "shovqin": st.sidebar.slider("Shovqin qo'shish (sinov uchun)", 0, 60, 0, 5),
    "kulrang": st.sidebar.checkbox("Kulrang (grayscale)"),
    "denoise": st.sidebar.checkbox("Shovqinni kamaytirish"),
    "alpha": st.sidebar.slider("Kontrast (alpha)", 0.3, 2.5, 1.0, 0.1),
    "beta": st.sidebar.slider("Yorqinlik (beta)", -80, 80, 0, 5),
    "clahe": st.sidebar.checkbox("CLAHE (moslashuvchan kontrast)"),
    "keskin": st.sidebar.checkbox("Keskinlashtirish"),
    "qiyalik": st.sidebar.checkbox("Qiyalikni tuzatish (deskew)"),
    "binar": st.sidebar.checkbox("Binarlash (oq fon, qora yozuv)"),
}

RUXSAT = {"JPEG", "PNG", "WEBP", "HEIF", "HEIC", "MPO"}
fayl = st.file_uploader("Formula tasvirini yuklang (JPG, JPEG, PNG; telefondagi HEIC/WEBP ham qabul qilinadi)",
                        help="Telefonda galereya ochilishi uchun fayl turi cheklanmagan, format yuklangandan keyin tekshiriladi.")

if fayl:
    try:
        asl = Image.open(fayl)
        asl.load()
    except Exception:
        st.error("Bu fayl rasm emas yoki formati qo'llab-quvvatlanmaydi. JPG, JPEG yoki PNG rasm yuklang.")
        st.stop()
    if (asl.format or "").upper() not in RUXSAT:
        st.error(f"{asl.format} formati qo'llab-quvvatlanmaydi. JPG, JPEG yoki PNG rasm yuklang.")
        st.stop()
    asl = ImageOps.exif_transpose(asl).convert("RGB")
    # Telefon rasmlari juda katta bo'ladi (12+ MP). Server xotirasini tejash uchun
    # yuklangan rasm darhol 1600 px gacha kichraytiriladi.
    asl_olcham = f"{asl.width}x{asl.height}"
    asl.thumbnail((1600, 1600))
    ishlangan_cv, qadamlar = qayta_ishlash(pil_to_cv(asl), s)
    ishlangan = cv_to_pil(ishlangan_cv)

    c1, c2 = st.columns(2)
    c1.image(asl, caption=f"Asl tasvir - {asl.width}x{asl.height} (yuklangan: {asl_olcham})", width="stretch")
    c2.image(ishlangan, caption=f"Qayta ishlangan - {ishlangan.width}x{ishlangan.height}", width="stretch")
    st.caption("Qo'llangan qadamlar: " + (", ".join(qadamlar) if qadamlar else "yo'q"))
    st.download_button("⬇️ Qayta ishlangan tasvirni yuklab olish", pil_png_bytes(ishlangan),
                       file_name="qayta_ishlangan.png", mime="image/png")

    tur = st.selectbox("So'rov turi (prompt)", list(PROMPTLAR))
    prompt = st.text_area("Prompt", PROMPTLAR[tur], height=110)
    rejim = st.radio("Modelga qaysi tasvir yuborilsin?",
                     ["Qayta ishlangan tasvir", "Asl tasvir", "Ikkalasini solishtirish"], horizontal=True)

    if st.button("🔍 Tahlil qilish", type="primary"):
        if not kalit:
            st.error("Avval Gemini API kalitini kiriting.")
        elif not prompt.strip():
            st.error("Prompt bo'sh bo'lmasligi kerak.")
        else:
            client = genai.Client(api_key=kalit)
            ishlar = {"Asl tasvir": [asl], "Qayta ishlangan tasvir": [ishlangan],
                      "Ikkalasini solishtirish": [asl, ishlangan]}[rejim]
            nomlar = {"Asl tasvir": ["Asl"], "Qayta ishlangan tasvir": ["Qayta ishlangan"],
                      "Ikkalasini solishtirish": ["Asl", "Qayta ishlangan"]}[rejim]
            ustunlar = st.columns(len(ishlar))
            for ust, rasm, nom in zip(ustunlar, ishlar, nomlar):
                with ust, st.spinner(f"{nom} tasvir tahlil qilinmoqda..."):
                    try:
                        matn, vaqt, ishlatilgan = gemini_tahlil(client, model, rasm, prompt, harorat)
                    except Exception as e:
                        st.error(f"Xatolik: {e}")
                        continue
                    st.subheader(f"{nom} tasvir natijasi")
                    formulalar = latex_ajratish(matn)
                    for f in formulalar:
                        try:
                            st.latex(f)
                        except Exception:
                            st.code(f, language="latex")
                    st.write(matn)
                    if formulalar:
                        with st.expander("LaTeX kodi (nusxa olish uchun)"):
                            st.code("\n\n".join(formulalar), language="latex")
                    st.caption(f"⏱ {vaqt:.2f} s | {len(matn.split())} so'z | {rasm.width}x{rasm.height} | model: {ishlatilgan}")
                    st.session_state.tarix.append({
                        "vaqt": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "fayl": fayl.name,
                        "tasvir": nom, "olcham": f"{rasm.width}x{rasm.height}",
                        "qayta_ishlash": ", ".join(qadamlar) if nom != "Asl" else "-",
                        "prompt_turi": tur, "model": ishlatilgan, "javob_vaqti_s": round(vaqt, 2),
                        "sozlar": len(matn.split()), "latex": " | ".join(formulalar), "natija": matn,
                    })

# ---------------------------------------------------------------
# 5. Natijalarni faylga saqlash
# ---------------------------------------------------------------
if st.session_state.tarix:
    st.divider()
    st.subheader("📒 Natijalar tarixi")
    st.dataframe([{k: v for k, v in r.items() if k != "natija"} for r in st.session_state.tarix],
                 width="stretch")
    oxirgi = st.session_state.tarix[-1]
    txt = (f"Fayl: {oxirgi['fayl']}\nTasvir: {oxirgi['tasvir']} ({oxirgi['olcham']})\n"
           f"Qayta ishlash: {oxirgi['qayta_ishlash']}\nPrompt: {oxirgi['prompt_turi']}\n"
           f"Model: {oxirgi['model']}\nVaqt: {oxirgi['javob_vaqti_s']} s\n\n{oxirgi['natija']}\n")
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(oxirgi)); w.writeheader(); w.writerows(st.session_state.tarix)
    d1, d2, d3 = st.columns(3)
    d1.download_button("💾 Oxirgi natija (.txt)", txt.encode("utf-8"), "natija.txt", "text/plain")
    d2.download_button("💾 Barcha natijalar (.csv)", buf.getvalue().encode("utf-8-sig"), "natijalar.csv", "text/csv")
    d3.download_button("💾 Barcha natijalar (.json)",
                       json.dumps(st.session_state.tarix, ensure_ascii=False, indent=2).encode("utf-8"),
                       "natijalar.json", "application/json")
