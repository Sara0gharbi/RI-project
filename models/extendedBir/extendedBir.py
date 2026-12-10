"""
Extended BIR - avec et sans données de pertinence, appliqué à results/index.pkl.

Forme des formules reprise du script de TP extendedBir.py :

    RSV(q, d_j) = somme sur t_i dans q ∩ d_j de   w_ij * qtf_i * poids_i

    w_ij   : poids TF-IDF du terme t_i dans le document d_j   (index["tfidf"])
    qtf_i  : poids binaire du terme dans la requête (1 si présent, 0 sinon)

    Sans pertinence :
        poids_i = log( (N - n_i + 0.5) / (n_i + 0.5) )

    Avec pertinence :
        poids_i = log( [(r_i + 0.5) / (R - r_i + 0.5)]
                     / [(n_i - r_i + 0.5) / (N - n_i - R + r_i + 0.5)] )

    N   : nombre de documents de la collection
    n_i : nombre de documents contenant t_i                      (index["df"])
    R   : nombre de documents pertinents pour la requête courante (MED.REL)
    r_i : nombre de documents pertinents de cette requête contenant t_i

Différence avec le BIR classique (models/BIR/BIR.py) : le BIR classique additionne
poids_i pour chaque terme présent (x_i binaire) ; l'Extended BIR multiplie poids_i
par le poids TF-IDF w_ij du terme dans le document.

Utilisation (depuis la racine du projet) :
    python models/extendedBir/extendedBir.py             # affiche la requête 1
    python models/extendedBir/extendedBir.py --qid 5     # affiche la requête 5
"""
import argparse
import pickle
from pathlib import Path

import numpy as np

# Chemins calculés à partir de l'emplacement du fichier : models/extendedBir/ -> racine
ROOT = Path(__file__).resolve().parents[2]
INDEX_PATH = ROOT / "results" / "index.pkl"
OUT_DIR = ROOT / "data" / "result"
OUT_PATH = OUT_DIR / "results_ExtendedBIR.pkl"

K = 10  # précision à 10


# =====================================================================
# Base commune
# =====================================================================
class _ExtendedBIR:
    """Matrice TF-IDF, statistiques de collection, sommation et classement."""

    def __init__(self, index):
        self.doc_ids = list(index["doc_ids"])                 # ids MEDLINE triés
        self.t2i = index["t2i"]                               # terme -> colonne
        self.N = len(self.doc_ids)                            # N
        self.W = np.asarray(index["tfidf"], dtype=float)      # w_ij  (documents x termes)
        self.n = np.asarray(index["df"], dtype=float)         # n_i
        self.pos = {d: k for k, d in enumerate(self.doc_ids)}  # doc_id -> ligne de W

    def _query_terms(self, q_tokens):
        """Colonnes des termes distincts de la requête présents dans le vocabulaire.
        Requête binaire : qtf_i = 1 pour ces termes, 0 pour tous les autres.
        Les termes absents du vocabulaire sont ignorés (qtf_i = 0)."""
        return sorted({self.t2i[t] for t in q_tokens if t in self.t2i})

    def _prob_weights(self, cols, **kw):  # redéfini dans chaque sous-classe
        raise NotImplementedError

    def scores(self, q_tokens, **kw):
        """RSV de tous les documents pour la requête (vecteur de taille N)."""
        cols = self._query_terms(q_tokens)
        if not cols:
            return np.zeros(self.N)
        qtf = np.ones(len(cols))                    # qtf_i = 1 (requête binaire)
        poids = self._prob_weights(cols, **kw)      # poids_i
        # somme_i w_ij * qtf_i * poids_i.
        # Si t_i est absent de d_j, w_ij = 0 : le terme ne contribue pas,
        # ce qui revient à ne sommer que sur q ∩ d_j (test w_ij > 0 du script de TP).
        return self.W[:, cols] @ (qtf * poids)

    def rank(self, q_tokens, **kw):
        """Classement complet [(doc_id, RSV), ...] par score décroissant.
        Tri stable : les ex-aequo gardent l'ordre des identifiants."""
        s = self.scores(q_tokens, **kw)
        order = np.argsort(-s, kind="stable")
        return [(self.doc_ids[i], float(s[i])) for i in order]


# =====================================================================
# 1) Extended BIR SANS données de pertinence
# =====================================================================
class ExtendedBIRWithoutRelevance(_ExtendedBIR):
    """poids_i = log( (N - n_i + 0.5) / (n_i + 0.5) )
    MED.REL n'est jamais utilisé ici (il sert seulement à l'évaluation P@10)."""

    def _prob_weights(self, cols):
        n = self.n[cols]
        return np.log((self.N - n + 0.5) / (n + 0.5))


# =====================================================================
# 2) Extended BIR AVEC données de pertinence
# =====================================================================
class ExtendedBIRWithRelevance(_ExtendedBIR):
    """poids_i = log( [(r_i+0.5)/(R-r_i+0.5)] / [(n_i-r_i+0.5)/(N-n_i-R+r_i+0.5)] )
    R et r_i sont recalculés pour chaque requête à partir de SES SEULS jugements :
    aucune information ne passe d'une requête à l'autre."""

    def __init__(self, index, rels):
        super().__init__(index)
        self.rels = rels  # {qid: set(doc_ids pertinents)}

    def relevance_counts(self, cols, qid):
        """R et vecteur r_i pour les termes `cols` de la requête qid."""
        rel_rows = [self.pos[d] for d in self.rels.get(qid, ()) if d in self.pos]
        R = len(rel_rows)
        if R == 0:
            return 0, np.zeros(len(cols))
        # r_i : documents pertinents contenant t_i (w_ij > 0 <=> terme présent)
        r = np.count_nonzero(self.W[np.ix_(rel_rows, cols)] > 0, axis=0).astype(float)
        return R, r

    def _prob_weights(self, cols, qid=None):
        if qid is None:
            raise ValueError("ExtendedBIRWithRelevance a besoin du qid de la requête (MED.REL)")
        N, n = self.N, self.n[cols]
        R, r = self.relevance_counts(cols, qid)
        # Le +0.5 garantit des numérateurs et dénominateurs > 0 : pas de division par zéro
        num = (r + 0.5) / (R - r + 0.5)
        den = (n - r + 0.5) / (N - n - R + r + 0.5)
        return np.log(num / den)


# =====================================================================
# Évaluation
# =====================================================================
def precision_at_k(ranking, relevant, k=K):
    """P@k = (nombre de documents pertinents parmi les k premiers) / k."""
    top = [d for d, _ in ranking[:k]]
    return sum(1 for d in top if d in relevant) / k


def run_model(model, q_proc, rels, needs_qid):
    """Classe tous les documents pour chaque requête et calcule P@10."""
    rankings, p10 = {}, {}
    for qid in sorted(q_proc):
        kw = {"qid": qid} if needs_qid else {}
        rankings[qid] = model.rank(q_proc[qid], **kw)
        p10[qid] = precision_at_k(rankings[qid], rels.get(qid, set()))
    return rankings, p10


def show_query(name, qid, query_text, ranking, relevant, k=K):
    """Affiche le top-k d'une requête, avec * pour les documents pertinents."""
    print(f"\n--- {name} | requête {qid} ---")
    print(f"Texte : {query_text.strip()[:150]}")
    print(f"{'Rang':>4}  {'Doc':>5}  {'RSV':>10}  Pertinent")
    for rank, (d, s) in enumerate(ranking[:k], start=1):
        print(f"{rank:>4}  {d:>5}  {s:>10.4f}  {'*' if d in relevant else ''}")
    found = [d for d, _ in ranking[:k] if d in relevant]
    print(f"Pertinents dans le top {k} : {found if found else 'aucun'}")
    print(f"P@{k} de cette requête : {len(found) / k:.2f}")


# =====================================================================
# Exécution sur les 30 requêtes
# =====================================================================
def main():
    parser = argparse.ArgumentParser(description="Extended BIR sur MEDLINE")
    parser.add_argument("--qid", type=int, default=None,
                        help="requête à afficher en détail (par défaut : la première)")
    args = parser.parse_args()

    if not INDEX_PATH.exists():
        raise SystemExit(f"Index introuvable : {INDEX_PATH}\nLancez d'abord : python preprocessing.py")

    with open(INDEX_PATH, "rb") as f:
        data = pickle.load(f)
    index, queries, q_proc, rels = data["index"], data["queries"], data["q_proc"], data["rels"]

    qid_show = args.qid if args.qid is not None else min(q_proc)
    if qid_show not in q_proc:
        raise SystemExit(f"Requête {qid_show} inconnue (requêtes disponibles : {min(q_proc)} à {max(q_proc)})")

    models = {
        "ExtendedBIR_sans_pertinence": (ExtendedBIRWithoutRelevance(index), False),
        "ExtendedBIR_avec_pertinence": (ExtendedBIRWithRelevance(index, rels), True),
    }

    all_rankings, mean_p10 = {}, {}
    for name, (model, needs_qid) in models.items():
        print("\n" + "=" * 70)
        print(f"MODÈLE : {name}")
        print("=" * 70)
        print(f"Documents indexés : {model.N}")
        print(f"Requêtes traitées : {len(q_proc)}")

        rankings, p10 = run_model(model, q_proc, rels, needs_qid)
        all_rankings[name] = rankings
        mean_p10[name] = float(np.mean(list(p10.values())))

        show_query(name, qid_show, queries[qid_show], rankings[qid_show], rels.get(qid_show, set()))
        print(f"\nP@{K} moyenne sur les {len(p10)} requêtes : {mean_p10[name]:.4f}")

    print("\n" + "=" * 70)
    print(f"COMPARAISON (P@{K} moyenne)")
    print("=" * 70)
    for name, v in mean_p10.items():
        print(f"  {name:<32} {v:.4f}")
    print("Remarque : le modèle avec pertinence utilise les jugements de la requête évaluée,")
    print("son P@10 est donc optimiste.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "wb") as f:
        pickle.dump(all_rankings, f)
    print(f"\nClassements sauvegardés dans {OUT_PATH}")


if __name__ == "__main__":
    main()