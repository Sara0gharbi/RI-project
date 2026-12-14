import numpy as np
import pandas as pd
import streamlit as st
import pickle
from pathlib import Path
from preprocessing import read_med_all, read_med_qry, read_med_rel, build_index, preprocess
from models.BIR.BIR import BIRWithRelevance, BIRWithoutRelevance
from models.BM25.BM25 import BM25
from models.LSI_VSM.models import LSI, VSM
from models.extendedBir.extendedBir import (
    ExtendedBIRWithRelevance,
    ExtendedBIRWithoutRelevance,
)
from models.jelinekMercer.jelinekMercer import JelinekMercer
from models.MLE.MLE import MLE
from models.Dirichlet.Dirichlet import Dirichlet
from metriques import (
    precision_at_k,
    recall_at_k,
    f1_at_k,
    mean_average_precision,
    courbe_precision_rappel,
)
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
def get_index():
    docs, _, _ = load_data()
    return build_index(docs)


@st.cache_resource
def get_model(model_name):
    idx = get_index()
    _, _, rels = load_data()
    models = {
        "BIR classique – sans pertinence": lambda: BIRWithoutRelevance(idx),
        "BIR classique – avec pertinence": lambda: BIRWithRelevance(idx, rels),
        "BIR étendu – sans pertinence": lambda: ExtendedBIRWithoutRelevance(idx),
        "BIR étendu – avec pertinence": lambda: ExtendedBIRWithRelevance(idx, rels),
        "VSM – cosinus": lambda: VSM(idx),
        "LSI – cosinus (k = 100)": lambda: LSI(idx, k=100),
        "BM25 (k1 = 1.2, b = 0.75)": lambda: BM25(idx, k1=1.2, b=0.75),
        "Modèle de langue – MLE": lambda: MLE(idx),
        "Jelinek-Mercer (λ = 0.2)": lambda: JelinekMercer(idx, lam=0.2),
        "Dirichlet (μ = 0.3·Navg)": lambda: Dirichlet(idx),
    }
    if model_name not in models:
        raise ValueError(f"Modèle inconnu : {model_name}")
    return models[model_name]()


@st.cache_data
def load_ltk_rankings():
    """Charge les classements LTK précalculés depuis results_LTK.pkl"""
    results_path = Path(__file__).parent / "results" / "results_LTK.pkl"
    if not results_path.exists():
        return None
    with open(results_path, "rb") as f:
        data = pickle.load(f)
    return data.get("LTK", {})


# Modèles disponibles (BIR + LTK)
MODELS = [
    "BIR classique – sans pertinence",
    "BIR classique – avec pertinence",
    "BIR étendu – sans pertinence",
    "BIR étendu – avec pertinence",
    "VSM – cosinus",
    "LSI – cosinus (k = 100)",
    "BM25 (k1 = 1.2, b = 0.75)",
    "Modèle de langue – MLE",
    "Jelinek-Mercer (λ = 0.2)",
    "Dirichlet (μ = 0.3·Navg)",
    "LTK (Learning to Rank)",
]


@st.cache_data
def run_model(model, qid):
    """Exécute un modèle pour une requête donnée.
    Pour LTK, utilise les classements précalculés.
    Pour BIR, calcule le classement à la volée."""
    _, queries, _ = load_data()

    if model == "LTK (Learning to Rank)":
        # Charger les classements LTK précalculés
        ltk_rankings = load_ltk_rankings()
        if ltk_rankings is None or qid not in ltk_rankings:
            return [], []
        ranking = ltk_rankings[qid]
        return [d for d, _ in ranking], [s for _, s in ranking]

    # Modèles BIR (calcul à la volée)
    m = get_model(model)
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
    top = min(top, len(ranking))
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
    precision = precision_at_k(ranking, relevant, top)
    recall = recall_at_k(ranking, relevant, top)
    f1 = f1_at_k(ranking, relevant, top)
    precision_col, recall_col, f1_col = st.columns(3)
    precision_col.metric(f"Précision@{top}", f"{precision:.4f}")
    recall_col.metric(f"Rappel@{top}", f"{recall:.4f}")
    f1_col.metric(f"F1@{top}", f"{f1:.4f}")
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
    st.subheader(f"Comparaison globale sur {len(qids)} requêtes")
    global_metrics = []
    for model_name in MODELS:
        rankings = {
            query_id: run_model(model_name, query_id)[0]
            for query_id in qids
        }
        precision_scores = [
            precision_at_k(rankings[query_id], rels.get(query_id, set()), K)
            for query_id in qids
        ]
        recall_scores = [
            recall_at_k(rankings[query_id], rels.get(query_id, set()), K)
            for query_id in qids
        ]
        f1_scores = [
            f1_at_k(rankings[query_id], rels.get(query_id, set()), K)
            for query_id in qids
        ]
        global_metrics.append({
            "Modèle": model_name,
            f"Précision moyenne@{K}": np.mean(precision_scores),
            f"Rappel moyen@{K}": np.mean(recall_scores),
            f"F1 moyen@{K}": np.mean(f1_scores),
            "MAP": mean_average_precision(rankings, rels),
        })
    st.dataframe(
        pd.DataFrame(global_metrics),
        hide_index=True,
        use_container_width=True,
    )

else:  # Gain (%)
    base = st.selectbox("Modèle de référence", MODELS)
