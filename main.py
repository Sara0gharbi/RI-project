import numpy as np
import pandas as pd
import streamlit as st
from preprocessing import read_med_all, read_med_qry, read_med_rel, build_index, preprocess
from models.BIR.BIR import BIRWithRelevance, BIRWithoutRelevance
from metriques import precision_at_k, recall_at_k, courbe_precision_rappel
import matplotlib.pyplot as plt

st.set_page_config(page_title="Lab 5 – Évaluation RI",
                   page_icon="🔎", layout="wide")


@st.cache_data
def load_data():
    docs = read_med_all("dataset/MED.ALL")
    queries = read_med_qry("dataset/MED.QRY")
    rels = read_med_rel("dataset/MED.REL")
    return docs, queries, rels


@st.cache_resource
def get_models():
    docs, queries, rels = load_data()
    idx = build_index(docs)
    return {
        "BIR classique – sans pertinence": BIRWithoutRelevance(idx),
        "BIR classique – avec pertinence": BIRWithRelevance(idx, rels),
    }


MODELS = list(get_models().keys())


@st.cache_data
def run_model(model, qid):
    _, queries, _ = load_data()
    m = get_models()[model]
    q = preprocess(queries[qid])
    ranked = m.rank(q, qid=qid) if "avec pertinence" in model else m.rank(q)
    return [d for d, _ in ranked], [s for _, s in ranked]


docs, queries, rels = load_data()
qids = sorted(queries)

with st.sidebar:
    st.header("⚙️ Paramètres")
    mode = st.radio("Mode d'évaluation", [
        "Résultats d'une requête",
        "Métriques d'une requête",
        "Courbes Précision–Rappel",
        "Comparaison globale (30 requêtes)",
        "Gain (%) – nDCG@20, requêtes 1–10",
    ])
    K = st.slider("Seuil K (P, R, F1)", 5, 50, 10, step=5)

    if mode in ("Résultats d'une requête", "Métriques d'une requête", "Courbes Précision–Rappel"):
        qid = st.selectbox(
            "Requête", qids, format_func=lambda i: f"Q{i} – {queries[i][:40]}")
    if mode in ("Résultats d'une requête", "Métriques d'une requête"):
        model = st.selectbox("Modèle", MODELS)
    if mode == "Courbes Précision–Rappel":
        chosen = st.multiselect("Modèle(s) à comparer",
                                MODELS, default=MODELS[:2])

st.title("🔎 Évaluation des systèmes de RI – MEDLINE")

if mode == "Résultats d'une requête":
    ranking, scores = run_model(model, qid)
    top = st.slider("Nombre de documents affichés", 5, 100, 20, step=5)
    st.info(f"**Q{qid}** : {queries[qid]}")
    st.dataframe(pd.DataFrame({
        "Rang": range(1, top + 1),
        "Doc": ranking[:top],
        "Score": np.round(scores[:top], 4),
        "Pertinent": ["✅" if d in rels[qid] else "" for d in ranking[:top]],
        "Extrait": [docs[d][:120] for d in ranking[:top]],
    }), hide_index=True, use_container_width=True)

elif mode == "Métriques d'une requête":
    top = st.slider("Nombre de documents selectionnés", 5, 100, 20, step=5)
    ranking, _ = run_model(model, qid)
    relevant = rels[qid]
    st.metric(f"Precision at {top}",
              f"{precision_at_k(ranking, relevant, top):.4f}")
    st.metric(f"Rappel at {top}", f"{recall_at_k(ranking, relevant, top):.4f}")
elif mode == "Courbes Précision–Rappel":
    c1, c2 = st.columns([1, 1])
    with c1:
        fig, ax = plt.subplots(figsize=(7, 5))

        relevant = rels[qid]

        for model_name in chosen:
            ranking, _ = run_model(model_name, qid)

            precisions, rappels = courbe_precision_rappel(
                ranking, relevant
            )

            ax.plot(rappels, precisions, label=model_name)

        ax.set_xlabel("Rappel")
        ax.set_ylabel("Précision")
        ax.set_title(f"Courbe Précision–Rappel – Q{qid}")
        ax.legend()
        ax.grid(True)

        st.pyplot(fig)
        plt.close(fig)


elif mode == "Comparaison globale (30 requêtes)":
    print("comparer tout les modeles")

else:  # Gain (%)
    base = st.selectbox("Modèle de référence", MODELS)
