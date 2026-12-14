"""
Applique le modèle de langue Dirichlet (mu = 0.3 * Navg) à toutes les requêtes de MED.QRY.

Entrée  : results/index.pkl            (produit par preprocessing.py)
Sortie  : results/results_Dirichlet.pkl -> {"LM_Dirichlet": {qid: [(doc_id, score), ...]}}

Lancement (depuis la racine du projet) :
    python models/Dirichlet/run_Dirichlet.py
    python models/Dirichlet/run_Dirichlet.py --qid 5      # top 10 de la requête 5
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from Dirichlet import Dirichlet

parser = argparse.ArgumentParser()
parser.add_argument("--qid", type=int, default=None, help="requête à afficher en détail")
args = parser.parse_args()

index_path = ROOT_DIR / "results" / "index.pkl"
if not index_path.exists():
    sys.exit(f"Fichier introuvable : {index_path}\nLancez d'abord :  python preprocessing.py")

with open(index_path, "rb") as f:
    data = pickle.load(f)
index, q_proc, rels = data["index"], data["q_proc"], data["rels"]

model = Dirichlet(index)
print(f"Dirichlet : Navg = {model.avdl:.2f}, mu = 0.3 * Navg = {model.mu:.2f}")

results = {"LM_Dirichlet": {qid: model.rank(toks) for qid, toks in q_proc.items()}}

p10 = []
for qid, ranking in results["LM_Dirichlet"].items():
    top10 = {d for d, _ in ranking[:10]}
    p10.append(len(top10 & rels.get(qid, set())) / 10)
print(f"P@10 moyenne sur {len(p10)} requêtes = {np.mean(p10):.3f}")

qid = args.qid if args.qid is not None else sorted(q_proc)[0]
relevant = rels.get(qid, set())
print(f"\nRequête {qid} : {data['queries'][qid].strip()[:100]}...")
print("Dirichlet - Top 10 (* = pertinent)")
for rank, (doc_id, score) in enumerate(results["LM_Dirichlet"][qid][:10], 1):
    print(f"{rank:2d}. doc {doc_id:4d}  log P(q|d)={score:.4f} {'*' if doc_id in relevant else ''}")

out = ROOT_DIR / "results" / "results_Dirichlet.pkl"
out.parent.mkdir(exist_ok=True)
with open(out, "wb") as f:
    pickle.dump(results, f)
print(f"\nClassements sauvegardés dans {out}")