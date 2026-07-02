"""
demo (streamlit): nalepi recenziju -> klasifikacija (negativna / ne-negativna) + pouzdanost.

ucitava serijalizovan najbolji model (results/models/best_model.joblib) koji
prima sirov tekst (pretprocesiranje je vec u pipeline-u).

pokretanje:  streamlit run app/streamlit_app.py
"""
import sys
import json
import math
from pathlib import Path

import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL_PATH = ROOT / "results" / "models" / "best_model.joblib"
META_PATH = ROOT / "results" / "models" / "best_model_meta.json"

st.set_page_config(page_title="Detekcija negativnih recenzija", page_icon="🔎")


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None, None
    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text("utf-8")) if META_PATH.exists() else {}
    return model, meta


def neg_confidence(model, text: str) -> float:
    """priblizna verovatnoca negativne klase (0-1)."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba([text])[0]
        idx = list(model.classes_).index(1)
        return float(proba[idx])
    if hasattr(model, "decision_function"):
        score = float(model.decision_function([text])[0])
        return 1.0 / (1.0 + math.exp(-score))  # sigmoidna aproksimacija
    return float(model.predict([text])[0])


def alert_threshold(model, meta) -> float | None:
    """CV-izabrani prag za visok recall (alert rezim), preveden u P(neg) skalu."""
    thr = (meta.get("threshold") or {}).get("threshold")
    if thr is None:
        return None
    if hasattr(model, "predict_proba"):
        val = float(thr)
    else:
        val = 1.0 / (1.0 + math.exp(-float(thr)))  # decision_function -> sigmoid
    return round(min(max(val, 0.0), 1.0), 2)


st.title("🔎 Detekcija negativnih recenzija")
st.caption("Osnovi računarske inteligencije, FTN Novi Sad 2025/2026 | SerbMR + char n-grami SVM")

model, meta = load_model()
if model is None:
    st.error("Model nije pronađen. Prvo pokreni: `python scripts/03_tune.py`")
    st.stop()

with st.sidebar:
    st.subheader("O modelu")
    if meta:
        st.write(f"**Model:** {meta.get('model_name','?')}")
        tm = meta.get("test_metrics", {})
        st.write(f"**macro F1 (test):** {tm.get('f1_macro','?')}")
        st.write(f"**recall neg:** {tm.get('recall_neg','?')}")
    st.caption("Negativna klasa = 1 (recenzija izražava nezadovoljstvo).")

default = "Naručio sam telefon, stiglo polomljeno i niko se ne javlja na reklamaciju. Katastrofa."
text = st.text_area("Unesi recenziju proizvoda (srpski, latinica ili ćirilica):",
                    value=default, height=140)

threshold = st.slider("Prag za 'negativna' (P(neg) >= prag); niži prag = veći recall, manje propuštenih žalbi",
                      0.0, 1.0, 0.5, 0.01)
thr_alert = alert_threshold(model, meta)
if thr_alert is not None:
    st.caption(f"Podrazumevano 0.5 je neutralna granica modela. Za alert režim (visok recall, "
               f"više lažnih alarma) spusti prag na ~{thr_alert} - to je prag izabran na CV-u "
               f"(recall neg 0.88 uz precision 0.51).")

if st.button("Klasifikuj", type="primary"):
    if not text.strip():
        st.warning("Unesi tekst recenzije.")
    else:
        conf = neg_confidence(model, text)
        is_neg = conf >= threshold
        if is_neg:
            st.error(f"### ⚠️ NEGATIVNA recenzija  -  P(neg) ≈ {conf:.2f}")
            st.write("Preporuka: prodavac treba da reaguje (kontakt kupca / reklamacija).")
        else:
            st.success(f"### ✅ NIJE negativna  -  P(neg) ≈ {conf:.2f}")
        st.progress(min(max(conf, 0.0), 1.0))
        st.caption("P(neg) je približna verovatnoća (sigmoidna aproksimacija decision_function za SVM, nije fitovana kalibracija).")

st.divider()
st.caption("Napomena: model je treniran na filmskim recenzijama (SerbMR); na recenzijama "
           "proizvoda performanse mogu da variraju (domain transfer).")
