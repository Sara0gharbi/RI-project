import numpy as np
import pandas as pd
import streamlit as st
import pickle
from models.Laplace.Laplace import Laplace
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
    courbe_interpolee,
    courbe_interpolee_moyenne,
    mean_interpolated_average_precision,
    mean_reciprocal_rank,
    r_precision,
    reciprocal_rank,
    average_precision,
    dcg_at_k,
    ndcg_at_k,
    mean_ndcg,
    gain_pourcentage,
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
        "Modèle de langue – Add-1 (Laplace)": lambda: Laplace(idx),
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
    "Modèle de langue – Add-1 (Laplace)",
    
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
    rp_col, rr_col, ap_col, dcg_col, ndcg_col = st.columns(5)
    rp_col.metric("R-Precision", f"{r_precision(ranking, relevant):.4f}")
    rr_col.metric("RR", f"{reciprocal_rank(ranking, relevant):.4f}")
    ap_col.metric("AP", f"{average_precision(ranking, relevant):.4f}")
    dcg_col.metric("DCG@20", f"{dcg_at_k(ranking, relevant, 20):.4f}")
    ndcg_col.metric("nDCG@20", f"{ndcg_at_k(ranking, relevant, 20):.4f}")
elif mode == "Courbes Précision–Rappel":
    c1, c2 = st.columns([1, 1])
    relevant = rels[qid]
    fig1, ax1 = plt.subplots(figsize=(7, 5))
    fig2, ax2 = plt.subplots(figsize=(7, 5))

    for model_name in chosen:
        ranking, _ = run_model(model_name, qid)
        precisions, rappels = courbe_precision_rappel(ranking, relevant)
        ax1.plot(rappels, precisions, label=model_name)
        interp, niveaux = courbe_interpolee(ranking, relevant)
        ax2.plot(niveaux, interp, marker="o", label=model_name)

    for ax, titre in ((ax1, f"Courbe Précision–Rappel – Q{qid}"),
                      (ax2, f"Courbe Précision–Rappel interpolée (11 niveaux) – Q{qid}")):
        ax.set_xlabel("Rappel")
        ax.set_ylabel("Précision")
        ax.set_title(titre)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.05)
        ax.grid(True)
        if chosen:
            ax.legend()

    with c1:
        st.pyplot(fig1)
    with c2:
        st.pyplot(fig2)
    plt.close(fig1)
    plt.close(fig2)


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
            "P@5 moyenne": np.mean([
                precision_at_k(rankings[q], rels.get(q, set()), 5) for q in qids]),
            "P@10 moyenne": np.mean([
                precision_at_k(rankings[q], rels.get(q, set()), 10) for q in qids]),
            "R-Precision": np.mean([
                r_precision(rankings[q], rels.get(q, set())) for q in qids]),
            "MRR": mean_reciprocal_rank(rankings, rels),
            "nDCG@20": mean_ndcg(rankings, rels, 20),
            "MAP": mean_average_precision(rankings, rels),
            "MAP interpolée": mean_interpolated_average_precision(rankings, rels),
        })
    st.dataframe(
        pd.DataFrame(global_metrics).round(4),
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Courbe de précision interpolée moyenne (30 requêtes)")
    fig, ax = plt.subplots(figsize=(8, 5))
    for model_name in MODELS:
        rankings = {q: run_model(model_name, q)[0] for q in qids}
        interp, niveaux = courbe_interpolee_moyenne(rankings, rels)
        ax.plot(niveaux, interp, marker="o", label=model_name)
    ax.set_xlabel("Rappel")
    ax.set_ylabel("Précision interpolée moyenne")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.grid(True)
    ax.legend(fontsize=7)
    st.pyplot(fig)
    plt.close(fig)

else:  # Gain (%)
    base = st.selectbox("Modèle de référence", MODELS)
    first10 = qids[:10]
    st.caption("Gain (%) = (nDCG@20 du modèle − nDCG@20 de la référence) / nDCG@20 de la "
               "référence × 100, sur les requêtes Q1 à Q10 (nDCG@20 moyen).")
    ndcg_par_modele = {}
    for model_name in MODELS:
        rankings = {q: run_model(model_name, q)[0] for q in first10}
        ndcg_par_modele[model_name] = mean_ndcg(rankings, rels, 20, first10)
    ndcg_base = ndcg_par_modele[base]
    lignes = []
    for model_name in MODELS:
        gain = gain_pourcentage(ndcg_par_modele[model_name], ndcg_base)
        lignes.append({
            "Modèle": model_name,
            "nDCG@20 moyen (Q1–Q10)": round(ndcg_par_modele[model_name], 4),
            "Gain (%)": None if gain is None else round(gain, 2),
        })
    if ndcg_base == 0:
        st.warning("Le nDCG@20 de la référence vaut 0 : gain non défini.")
    st.dataframe(pd.DataFrame(lignes), hide_index=True, use_container_width=True)
