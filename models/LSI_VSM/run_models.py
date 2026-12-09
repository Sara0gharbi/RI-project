"""Applique VSM et LSI (k=100) à toutes les requêtes de MED.QRY.
Entrée  : index.pkl (produit par preprocessing.py)
Sortie  : results.pkl  ->  {"VSM": {qid: [(doc_id, score), ...]}, "LSI": {...}}
"""
import pickle, sys
import numpy as np
from models import VSM, LSI
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

path = sys.argv[1] if len(sys.argv) > 1 else "results/index.pkl"
data = pickle.load(open(path, "rb"))
index, q_proc, rels = data["index"], data["q_proc"], data["rels"]

print(f"{len(index['doc_ids'])} documents, {len(index['vocab'])} termes, {len(q_proc)} requêtes")

models = {"VSM": VSM(index),
          "LSI": LSI(index, k=100)}
print(f"LSI : k = {models['LSI'].k}")

results = {name: {qid: m.rank(toks) for qid, toks in q_proc.items()}
           for name, m in models.items()}

# Vérification rapide : P@10 moyenne (l'évaluation complète viendra ensuite)
for name, res in results.items():
    p10 = [len({d for d, _ in r[:10]} & rels.get(q, set())) / 10 for q, r in res.items()]
    print(f"{name} : P@10 moyenne = {np.mean(p10):.3f}")

# Aperçu : top 10 de la première requête
q1 = sorted(q_proc)[0]
print(f"\nRequête {q1} : {data['queries'][q1].strip()[:100]}...")
for name, res in results.items():
    print(f"\n{name} - top 10 (* = pertinent)")
    for rank, (d, s) in enumerate(res[q1][:10], 1):
        print(f"{rank:2d}. doc {d:4d}  score={s:.4f} {'*' if d in rels.get(q1, set()) else ''}")

pickle.dump(results, open(ROOT_DIR / "results" / "results_LSI_VSM.pkl", "wb"))
print("\nClassements sauvegardés dans results.pkl")