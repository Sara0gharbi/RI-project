import numpy as np
import pandas as pd
from collections import defaultdict

# Convention : `retrieved` = liste ordonnée d'identifiants de documents (rang 1 en premier),
#              `relevant`  = ensemble des documents pertinents (MED.REL, jugements binaires).
# Une liste `retrieved` vide ou courte est acceptée (cas du modèle MLE).

NIVEAUX_RAPPEL = [i / 10 for i in range(11)]   # 0.0, 0.1, ..., 1.0


# precision sur K niveau de documents , pour avoir la precision normal on choisi k maximum
def precision_at_k(retrieved, relevant, k):
    if k == 0:
        return 0.0
    return len(set(retrieved[:k]) & set(relevant)) / k

# rappel sur K niveau de documents , pour avoir le rappel normal on choisi un k maximum
def recall_at_k(retrieved, relevant, k):
    rel = set(relevant)
    if not rel:
        return 0.0
    return len(set(retrieved[:k]) & rel) / len(rel)

def f1_at_k(retrieved, relevant, k):
    """Return the harmonic mean of precision and recall at k."""
    precision = precision_at_k(retrieved, relevant, k)
    recall = recall_at_k(retrieved, relevant, k)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def average_precision(retrieved, relevant):
    """Return average precision for one ranked list."""
    relevant = set(relevant)
    if not relevant:
        return 0.0

    found = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            found += 1
            precision_sum += found / rank
    return precision_sum / len(relevant)


def mean_average_precision(rankings, relevant_by_query):
    """Return mean average precision across the query ids in rankings."""
    if not rankings:
        return 0.0
    return sum(
        average_precision(ranking, relevant_by_query.get(qid, set()))
        for qid, ranking in rankings.items()
    ) / len(rankings)


# ---------------------------------------------------------------------------
# Courbe précision-rappel (un point par rang) et courbe interpolée
# ---------------------------------------------------------------------------

# les valeurs de la courbe precision rappel : un point a chaque rang 1, 2, ..., len(retrieved)
def courbe_precision_rappel(retrieved, relevant):
    rel = set(relevant)
    precisions, rappels = [], []
    if not rel:
        return precisions, rappels
    trouves = 0
    for rang, doc_id in enumerate(retrieved, start=1):
        if doc_id in rel:
            trouves += 1
        precisions.append(trouves / rang)
        rappels.append(trouves / len(rel))
    return precisions, rappels


def courbe_interpolee(retrieved, relevant, niveaux=NIVEAUX_RAPPEL):
    """Précision interpolée aux 11 niveaux de rappel standard.

    p_interp(r) = max des précisions obtenues à un rappel >= r (0 si aucun rang n'atteint r).
    Retourne (précisions_interpolées, niveaux_de_rappel).
    """
    precisions, rappels = courbe_precision_rappel(retrieved, relevant)
    interp = []
    for niveau in niveaux:
        candidats = [p for p, r in zip(precisions, rappels) if r >= niveau - 1e-12]
        interp.append(max(candidats) if candidats else 0.0)
    return interp, list(niveaux)


def average_precision_interpolee(retrieved, relevant):
    """Moyenne des 11 précisions interpolées d'une requête."""
    if not set(relevant):
        return 0.0
    interp, _ = courbe_interpolee(retrieved, relevant)
    return float(np.mean(interp))


def mean_interpolated_average_precision(rankings, relevant_by_query):
    """MAP interpolée : moyenne, sur les requêtes, de la précision moyenne interpolée."""
    if not rankings:
        return 0.0
    return sum(
        average_precision_interpolee(ranking, relevant_by_query.get(qid, set()))
        for qid, ranking in rankings.items()
    ) / len(rankings)


def courbe_interpolee_moyenne(rankings, relevant_by_query):
    """Courbe interpolée moyenne sur toutes les requêtes (11 niveaux)."""
    courbes = [
        courbe_interpolee(ranking, relevant_by_query.get(qid, set()))[0]
        for qid, ranking in rankings.items()
    ]
    return list(np.mean(courbes, axis=0)), list(NIVEAUX_RAPPEL)


# ---------------------------------------------------------------------------
# R-Precision, Reciprocal Rank
# ---------------------------------------------------------------------------

def r_precision(retrieved, relevant):
    """Précision au rang R, avec R = nombre de documents pertinents de la requête."""
    R = len(set(relevant))
    if R == 0:
        return 0.0
    return precision_at_k(retrieved, relevant, R)


def reciprocal_rank(retrieved, relevant):
    """1 / rang du premier document pertinent (0 s'il n'y en a aucun)."""
    rel = set(relevant)
    for rang, doc_id in enumerate(retrieved, start=1):
        if doc_id in rel:
            return 1.0 / rang
    return 0.0


def mean_reciprocal_rank(rankings, relevant_by_query):
    if not rankings:
        return 0.0
    return sum(
        reciprocal_rank(ranking, relevant_by_query.get(qid, set()))
        for qid, ranking in rankings.items()
    ) / len(rankings)


# ---------------------------------------------------------------------------
# DCG@k, nDCG@k (jugements binaires : gain 1 si pertinent, 0 sinon)
# ---------------------------------------------------------------------------

def dcg_at_k(retrieved, relevant, k=20):
    """DCG@k = somme_{i=1..k} rel_i / log2(i + 1).

    Pour des jugements binaires c'est identique à rel_1 + somme_{i>=2} rel_i / log2(i).
    """
    rel = set(relevant)
    return sum(
        1.0 / np.log2(rang + 1)
        for rang, doc_id in enumerate(retrieved[:k], start=1)
        if doc_id in rel
    )


def ndcg_at_k(retrieved, relevant, k=20):
    """nDCG@k = DCG@k / DCG idéal (tous les pertinents en tête, dans la limite de k)."""
    n_rel = len(set(relevant))
    if n_rel == 0:
        return 0.0
    ideal = sum(1.0 / np.log2(rang + 1) for rang in range(1, min(k, n_rel) + 1))
    return dcg_at_k(retrieved, relevant, k) / ideal


# ---------------------------------------------------------------------------
# Gain (%)
# ---------------------------------------------------------------------------

def gain_pourcentage(valeur, base):
    """Gain (%) = (valeur - base) / base * 100 ; None si la base vaut 0."""
    if base == 0:
        return None
    return (valeur - base) / base * 100


def mean_ndcg(rankings, relevant_by_query, k=20, qids=None):
    """nDCG@k moyen sur les requêtes `qids` (toutes celles de `rankings` par défaut)."""
    qids = list(rankings) if qids is None else list(qids)
    if not qids:
        return 0.0
    return float(np.mean([
        ndcg_at_k(rankings[q], relevant_by_query.get(q, set()), k) for q in qids
    ]))


# ---------------------------------------------------------------------------
# Toutes les métriques d'une requête en une fois
# ---------------------------------------------------------------------------

def evaluer_requete(retrieved, relevant, k=10):
    """Dictionnaire de toutes les métriques pour une requête."""
    return {
        "P@5": precision_at_k(retrieved, relevant, 5),
        "P@10": precision_at_k(retrieved, relevant, 10),
        f"R@{k}": recall_at_k(retrieved, relevant, k),
        f"F1@{k}": f1_at_k(retrieved, relevant, k),
        "R-Precision": r_precision(retrieved, relevant),
        "RR": reciprocal_rank(retrieved, relevant),
        "AP": average_precision(retrieved, relevant),
        "AP interpolée": average_precision_interpolee(retrieved, relevant),
        "DCG@20": dcg_at_k(retrieved, relevant, 20),
        "nDCG@20": ndcg_at_k(retrieved, relevant, 20),
    }
