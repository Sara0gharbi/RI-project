from models.Dirichlet.Dirichlet import Dirichlet
from models.MLE.MLE import MLE
from models.jelinekMercer.jelinekMercer import JelinekMercer
from models.LSI_VSM.models import VSM, LSI
from models.extendedBir.extendedBir import ExtendedBIRWithoutRelevance, ExtendedBIRWithRelevance
from models.BIR.BIR import BIRWithoutRelevance, BIRWithRelevance
from models.BM25.BM25 import BM25
from lightgbm import LGBMRanker
import numpy as np
import argparse
import pickle
import sys
from pathlib import Path

# Import NDCG from metriques module
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from metriques import ndcg_at_k, mean_ndcg

# Chemins calculés à partir de l'emplacement du fichier : models/LTK/ -> racine
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


# Import des modèles de base pour recalculer les RSV si nécessaire

K = 100  # nombre de candidats par requête (top-K BM25)


# ============================================================
# 1. Chargement des données et RSV des modèles de base
# ============================================================
def load_or_compute_rsv(index, q_proc, rels):
    """Calcule les RSV (scores) de tous les modèles de base pour toutes les requêtes."""
    models = {
        "bm25": BM25(index),
        "bir_sans": BIRWithoutRelevance(index),
        "bir_avec": BIRWithRelevance(index, rels),
        "extbir_sans": ExtendedBIRWithoutRelevance(index),
        "extbir_avec": ExtendedBIRWithRelevance(index, rels),
        "VSM_cosinus": lambda: VSM(index),
        "LSI_cosinus_k100": lambda: LSI(index, k=100),
        "BM25_k1_1.2_b_0.75": lambda: BM25(index, k1=1.2, b=0.75),
        "MLE": lambda: MLE(index),
        "JelinekMercer_lambda_0.2": lambda: JelinekMercer(index, lam=0.2),
        "Dirichlet_mu_0.3Navg": lambda: Dirichlet(index),
    }

    # Instancier les modèles qui sont des lambdas
    instantiated_models = {}
    for name, model in models.items():
        if callable(model) and not hasattr(model, 'rank'):
            instantiated_models[name] = model()
        else:
            instantiated_models[name] = model

    rsv = {name: {} for name in instantiated_models}
    for qid, tokens in q_proc.items():
        for name, model in instantiated_models.items():
            if name in ("bir_avec", "extbir_avec"):
                ranking = model.rank(tokens, qid=qid)
            else:
                ranking = model.rank(tokens)
            # Convertir en vecteur de scores pour tous les documents
            scores = np.zeros(len(index["doc_ids"]))
            doc_to_idx = {d: i for i, d in enumerate(index["doc_ids"])}
            for doc_id, score in ranking:
                if doc_id in doc_to_idx:
                    scores[doc_to_idx[doc_id]] = score
            rsv[name][qid] = scores

    return rsv


# ============================================================
# 2. Construction des features pour LGBMRanker
# ============================================================
def construire(requetes, rsv, qrels, modeles=None):
    """
    Construit la matrice de features X, labels y, et groupes pour LGBMRanker.

    rsv[modele][q]  : tableau numpy des scores de tous les docs pour la requête q
    qrels[q]        : ensemble des ids de docs pertinents pour q
    modeles         : liste des noms de modèles à utiliser (défaut: tous)
    """
    if modeles is None:
        modeles = list(rsv.keys())

    X, y, group = [], [], []
    for q in requetes:
        # Candidats = top K selon BM25 (le meilleur modèle de base)
        top = np.argsort(-rsv["bm25"][q])[:K]

        # Une colonne par modèle, pour ces K docs
        cols = []
        for m in modeles:
            s = rsv[m][q][top]
            # Normalisation par requête (min-max)
            s = (s - s.min()) / (s.max() - s.min() + 1e-9)
            cols.append(s)

        X.append(np.column_stack(cols))
        y.append([1 if d in qrels.get(q, set()) else 0 for d in top])
        group.append(len(top))

    return np.vstack(X), np.concatenate(y), group


# ============================================================
# 3. Split train/val/test
# ============================================================
def split_data(requetes, rsv, qrels, train_ratio=0.6, val_ratio=0.2, seed=42):
    """
    Split les requêtes en train/val/test de manière déterministe.
    """
    np.random.seed(seed)
    requetes = sorted(requetes)
    np.random.shuffle(requetes)

    n = len(requetes)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_q = requetes[:n_train]
    val_q = requetes[n_train:n_train + n_val]
    test_q = requetes[n_train + n_val:]

    X_train, y_train, group_train = construire(train_q, rsv, qrels)
    X_val, y_val, group_val = construire(val_q, rsv, qrels)
    # y_test, group_test non utilisés
    X_test, _, _ = construire(test_q, rsv, qrels)

    return (X_train, y_train, group_train,
            X_val, y_val, group_val,
            X_test,
            train_q, val_q, test_q)


# ============================================================
# 4. Entraînement et prédiction
# ============================================================
def ndcg_custom_metric(y_true, y_pred):
    """
    Métrique NDCG personnalisée pour LightGBM sklearn API utilisant ndcg_at_k de metriques.py.
    y_true: labels binaires (1 = pertinent, 0 = non pertinent)
    y_pred: scores prédits
    """
    from metriques import ndcg_at_k

    # Pour l'API sklearn, les groupes ne sont pas passés directement
    # On suppose que les données sont déjà groupées par requête consécutivement
    # Mais nous n'avons pas accès aux groupes ici facilement
    # Pour l'instant, on calcule NDCG global (non idéal pour LTR)

    # Si y_true est 1D, on essaie de calculer NDCG@10 global
    # Sinon, on suppose un seul groupe
    if y_true.ndim == 1:
        # Essayer de déduire les groupes - pour LTR, les données sont souvent
        # organisées par requête consécutivement
        # Ici on ne peut pas facilement le faire, on utilise un fallback
        relevant = set(np.where(y_true == 1)[0])
        ranked_indices = np.argsort(-y_pred)
        k = min(10, len(y_pred))
        ndcg = ndcg_at_k(ranked_indices, relevant, k)
        return 'ndcg_custom', ndcg, True
    else:
        # Multi-groupe (rare)
        return 'ndcg_custom', 0.0, True


def train_ranker(X_train, y_train, group_train, X_val, y_val, group_val):
    """Entraîne le LGBMRanker avec early stopping en utilisant NDCG personnalisé."""
    ranker = LGBMRanker(
        objective="lambdarank",
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=7,
        min_child_samples=5,
        metric="ndcg",  # On garde aussi le ndcg natif pour référence
        eval_at=[10],
        verbose=-1,
    )
    ranker.fit(
        X_train, y_train, group=group_train,
        eval_set=[(X_val, y_val)], eval_group=[group_val],
        eval_at=[10],
        eval_metric=ndcg_custom_metric,  # Métrique personnalisée
        callbacks=None,
    )
    return ranker


def predict_ranking(ranker, rsv, modeles, qid, top_k=10):
    """Prédit le classement pour une requête donnée."""
    # Candidats = top K BM25
    top = np.argsort(-rsv["bm25"][qid])[:K]

    # Features pour ces candidats
    cols = []
    for m in modeles:
        s = rsv[m][qid][top]
        s = (s - s.min()) / (s.max() - s.min() + 1e-9)
        cols.append(s)
    X_q = np.column_stack(cols)

    # Prédiction
    scores = ranker.predict(X_q)
    order = np.argsort(-scores, kind="stable")

    # Retourner top-k doc_ids avec scores LTK
    doc_ids = index["doc_ids"]
    return [(doc_ids[top[i]], float(scores[i])) for i in order[:top_k]]


def evaluate_ranker(ranker, rsv, qrels, modeles, test_q, k=10):
    """Évalue le ranker sur un ensemble de requêtes en utilisant NDCG@k de metriques.py."""
    ndcg_list = []
    for qid in test_q:
        ranking = predict_ranking(ranker, rsv, modeles, qid, top_k=k)
        ranked_doc_ids = [d for d, _ in ranking]
        relevant = qrels.get(qid, set())
        ndcg = ndcg_at_k(ranked_doc_ids, relevant, k)
        ndcg_list.append(ndcg)
    return np.mean(ndcg_list)


# ============================================================
# 5. Script principal
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="LTK - Learning to Rank sur MEDLINE")
    parser.add_argument("--qid", type=int, default=None,
                        help="requête à afficher en détail")
    parser.add_argument("--train-ratio", type=float,
                        default=0.6, help="ratio train")
    parser.add_argument("--val-ratio", type=float,
                        default=0.2, help="ratio validation")
    parser.add_argument("--seed", type=int, default=42, help="seed aléatoire")
    args = parser.parse_args()

    # --- Chargement index + données ---
    index_path = ROOT_DIR / "results" / "index.pkl"
    if not index_path.exists():
        raise SystemExit(
            f"Index introuvable : {index_path}\nLancez d'abord : python preprocessing.py")

    with open(index_path, "rb") as f:
        data = pickle.load(f)

    global index  # pour predict_ranking
    index = data["index"]
    queries = data["queries"]
    q_proc = data["q_proc"]
    rels = data["rels"]

    print(f"Documents indexés : {len(index['doc_ids'])}")
    print(f"Requêtes traitées : {len(q_proc)}")

    # --- Calcul des RSV des modèles de base ---
    print("\nCalcul des RSV des modèles de base...")
    rsv = load_or_compute_rsv(index, q_proc, rels)
    modeles = list(rsv.keys())
    print(f"Modèles utilisés : {modeles}")

    # --- Split train/val/test ---
    print("\nSplit train/val/test...")
    (X_train, y_train, group_train,
     X_val, y_val, group_val,
     X_test,
     train_q, val_q, test_q) = split_data(
        list(q_proc.keys()), rsv, rels,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed
    )
    print(
        f"Train: {len(train_q)} requêtes, Val: {len(val_q)} requêtes, Test: {len(test_q)} requêtes")
    print(
        f"X_train: {X_train.shape}, X_val: {X_val.shape}, X_test: {X_test.shape}")

    # --- Entraînement ---
    print("\nEntraînement LGBMRanker...")
    ranker = train_ranker(X_train, y_train, group_train,
                          X_val, y_val, group_val)

    # --- Évaluation ---
    print("\nÉvaluation (NDCG@10)...")
    train_ndcg = evaluate_ranker(ranker, rsv, rels, modeles, train_q, k=10)
    val_ndcg = evaluate_ranker(ranker, rsv, rels, modeles, val_q, k=10)
    test_ndcg = evaluate_ranker(ranker, rsv, rels, modeles, test_q, k=10)
    print(f"NDCG@10 Train: {train_ndcg:.4f}")
    print(f"NDCG@10 Val:   {val_ndcg:.4f}")
    print(f"NDCG@10 Test:  {test_ndcg:.4f}")

    # Aussi évaluer avec NDCG@20 pour cohérence avec les autres métriques
    print("\nÉvaluation (NDCG@20)...")
    train_ndcg20 = evaluate_ranker(ranker, rsv, rels, modeles, train_q, k=20)
    val_ndcg20 = evaluate_ranker(ranker, rsv, rels, modeles, val_q, k=20)
    test_ndcg20 = evaluate_ranker(ranker, rsv, rels, modeles, test_q, k=20)
    print(f"NDCG@20 Train: {train_ndcg20:.4f}")
    print(f"NDCG@20 Val:   {val_ndcg20:.4f}")
    print(f"NDCG@20 Test:  {test_ndcg20:.4f}")

    # --- Classements complets sur test ---
    print("\nGénération des classements complets...")
    all_rankings = {}
    for qid in sorted(q_proc):
        all_rankings[qid] = predict_ranking(
            ranker, rsv, modeles, qid, top_k=1000)

    # --- Affichage détail d'une requête ---
    qid_show = args.qid if args.qid is not None else min(q_proc)
    if qid_show not in q_proc:
        raise SystemExit(
            f"Requête {qid_show} inconnue (disponibles : {min(q_proc)} à {max(q_proc)})")

    relevant = rels.get(qid_show, set())
    ranking = all_rankings[qid_show]
    ranked_doc_ids = [d for d, _ in ranking]
    print(f"\nRequête {qid_show} : {queries[qid_show].strip()[:100]}...")
    print(f"Termes indexés : {q_proc[qid_show]}")

    # Calculer NDCG@10 et NDCG@20 pour cette requête
    ndcg10 = ndcg_at_k(ranked_doc_ids, relevant, 10)
    ndcg20 = ndcg_at_k(ranked_doc_ids, relevant, 20)
    print(f"NDCG@10: {ndcg10:.4f}, NDCG@20: {ndcg20:.4f}")

    print("\nLTK - Top 10 (* = pertinent)")
    for rank, (doc_id, score) in enumerate(ranking[:10], 1):
        print(
            f"{rank:2d}. doc {doc_id:4d}  score={score:.4f} {'*' if doc_id in relevant else ''}")
    found = [d for d, _ in ranking[:10] if d in relevant]
    print(
        f"Documents pertinents dans le top 10 : {found if found else 'aucun'}  ({len(found)}/10)")

    # --- Sauvegarde ---
    out_path = ROOT_DIR / "results" / "results_LTK.pkl"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump({"LTK": all_rankings}, f)
    print(f"\nClassements sauvegardés dans {out_path}")

    # Sauvegarder aussi le modèle
    model_path = ROOT_DIR / "results" / "ltk_ranker.txt"
    ranker.booster_.save_model(str(model_path))
    print(f"Modèle sauvegardé dans {model_path}")


if __name__ == "__main__":
    main()
