
"""
Applique le modèle de langue avec lissage de Laplace (Add-1) à toutes les requêtes de MED.QRY.

Entrée  : results/index.pkl            (produit par preprocessing.py)
Sortie  : results/results_Laplace.pkl  ->  {"LM_Laplace": {qid: [(doc_id, score), ...]}}

Lancement (depuis la racine du projet) :  python models/Laplace/run_Laplace.py
"""
import pickle
from pathlib import Path

from Laplace import Laplace

ROOT_DIR = Path(__file__).resolve().parents[2]

with open(ROOT_DIR / "results" / "index.pkl", "rb") as f:
    data = pickle.load(f)
index, q_proc, rels = data["index"], data["q_proc"], data["rels"]

model = Laplace(index)
results = {"LM_Laplace": {qid: model.rank(toks) for qid, toks in q_proc.items()}}

p10 = []
for qid, ranking in sorted(results["LM_Laplace"].items()):
    top10 = {d for d, _ in ranking[:10]}
    p10.append(len(top10 & rels.get(qid, set())) / 10)
    absents = [t for t in q_proc[qid] if t not in index["t2i"]]
    print(
        f"Q{qid:2d} : {len(ranking):4d} documents classés | P@10 = {p10[-1]:.2f}"
        + (f"  | hors-vocabulaire : {absents}" if absents else "")
    )

print(f"\nP@10 moyenne (Laplace) : {sum(p10) / len(p10):.3f}")

with open(ROOT_DIR / "results" / "results_Laplace.pkl", "wb") as f:
    pickle.dump(results, f)
print("Classements sauvegardés dans results/results_Laplace.pkl")