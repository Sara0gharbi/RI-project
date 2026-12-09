"""
Applique les deux variantes du BIR à toutes les requêtes de MED.QRY.

Modèles :
    1. BIR sans données de pertinence
    2. BIR avec données de pertinence

Entrée  : index.pkl (produit par preprocessing.py)

Sortie  : results_BIR.pkl
          {
              "BIR_sans_pertinence": {qid: [(doc_id, score), ...]},
              "BIR_avec_pertinence": {qid: [(doc_id, score), ...]}
          }
"""

import pickle
import sys
import numpy as np

from pathlib import Path
import sys
from BIR import BIRWithRelevance, BIRWithoutRelevance

# ============================================================
# 1. Chargement des données
# ============================================================

# Racine du projet : Projet RI/
ROOT_DIR = Path(__file__).resolve().parents[2]

# Chemin vers index.pkl
# path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT_DIR / "data" / "result" / "index.pkl"
# path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT_DIR / "results" / "index.pkl"
path = sys.argv[1] if len(sys.argv) > 1 else "results/index.pkl"
with open(path, "rb") as f:
    data = pickle.load(f)

index = data["index"]
q_proc = data["q_proc"]
rels = data["rels"]

print(f"{len(index['doc_ids'])} documents")
print(f"{len(index['vocab'])} termes")
print(f"{len(q_proc)} requêtes")


# ============================================================
# 2. Initialisation des deux modèles BIR
# ============================================================

models = {
    "BIR_sans_pertinence": BIRWithoutRelevance(index),

    "BIR_avec_pertinence": BIRWithRelevance(index, rels)
}


# ============================================================
# 3. Exécution des modèles sur toutes les requêtes
# ============================================================

def run(name, model, qid, tokens):

    if name == "BIR_avec_pertinence":
        # Ce modèle nécessite l'identifiant de la requête
        return model.rank(tokens, qid=qid)

    else:
        # Ce modèle ne nécessite pas les données de pertinence
        return model.rank(tokens)


results = {}

for name, model in models.items():

    print(f"\nExécution de {name}...")

    results[name] = {}

    for qid, tokens in q_proc.items():

        results[name][qid] = run(name, model, qid, tokens)

    print(f"{len(results[name])} requêtes traitées.")


# ============================================================
# 4. Évaluation : Precision at 10 (P@10)
# ============================================================

print("\n========== ÉVALUATION BIR ==========")

for name, res in results.items():

    p10 = []

    for qid, ranking in res.items():

        top10 = {doc_id for doc_id, score in ranking[:10]}

        relevant = rels.get(qid, set())

        precision = len(top10 & relevant) / 10

        p10.append(precision)

    print(f"{name} : P@10 moyenne = {np.mean(p10):.3f}")


# ============================================================
# 5. Affichage du Top 10 pour la première requête
# ============================================================

q1 = sorted(q_proc)[0]

print(f"\nRequête {q1} : {data['queries'][q1].strip()[:100]}...")

for name, res in results.items():

    print(f"\n{name} - Top 10 (* = pertinent)")

    for rank, (doc_id, score) in enumerate(res[q1][:10], 1):

        relevant = "*" if doc_id in rels.get(q1, set()) else ""

        print(
            f"{rank:2d}. doc {doc_id:4d} "
            f"score={score:.4f} {relevant}"
        )


# ============================================================
# 6. Sauvegarde des résultats
# ============================================================

with open( ROOT_DIR / "results" / "results_BIR.pkl", "wb") as f:
    pickle.dump(results, f)

print("\nClassements sauvegardés dans results_BIR.pkl")
