"""
Applique BM25 (k1 = 1.2, b = 0.75) à toutes les requêtes de MED.QRY.

Entrée  : results/index.pkl      (produit par preprocessing.py)
Sortie  : results/results_BM25.pkl  ->  {"BM25": {qid: [(doc_id, score), ...]}}

Lancement (depuis la racine du projet) :
    python models/BM25/run_BM25.py                 # top 10 de la 1re requête
    python models/BM25/run_BM25.py --qid 5         # top 10 de la requête 5
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from BM25 import BM25

# ============================================================
# 1. Chargement de l'index (aucun re-prétraitement)
# ============================================================
parser = argparse.ArgumentParser()
parser.add_argument("--index", type=Path, default=ROOT_DIR / "Projet RI" / "results" / "index.pkl")
parser.add_argument("--qid", type=int, default=None, help="requête à afficher en détail")
args = parser.parse_args()

if not args.index.exists():
    sys.exit(f"Fichier introuvable : {args.index}\nLancez d'abord :  python preprocessing.py")

with open(args.index, "rb") as f:
    data = pickle.load(f)
index, q_proc, rels = data["index"], data["q_proc"], data["rels"]

print(f"Documents indexés  : {len(index['doc_ids'])}")
print(f"Requêtes traitées  : {len(q_proc)}")

# ============================================================
# 2. Modèle et classement de toutes les requêtes
#    (rels n'est PAS passé au modèle : il ne sert qu'à l'évaluation)
# ============================================================
model = BM25(index, k1=1.2, b=0.75)
print(f"BM25 : k1 = {model.k1}, b = {model.b}, avdl = {model.avdl:.2f}")

results = {"BM25": {qid: model.rank(toks) for qid, toks in q_proc.items()}}

# ============================================================
# 3. Évaluation : P@10 (jugements MED.REL de la requête concernée)
# ============================================================
p10 = []
for qid, ranking in results["BM25"].items():
    top10 = {d for d, _ in ranking[:10]}
    p10.append(len(top10 & rels.get(qid, set())) / 10)
print(f"\nBM25 : P@10 moyenne sur {len(p10)} requêtes = {np.mean(p10):.3f}")

# ============================================================
# 4. Détail du top 10 d'une requête
# ============================================================
qid = args.qid if args.qid is not None else sorted(q_proc)[0]
if qid not in q_proc:
    sys.exit(f"Requête {qid} inconnue (disponibles : {sorted(q_proc)[0]}..{sorted(q_proc)[-1]})")
relevant = rels.get(qid, set())
ranking = results["BM25"][qid]

print(f"\nRequête {qid} : {data['queries'][qid].strip()[:100]}...")
print(f"Termes indexés : {q_proc[qid]}")
print("\nBM25 - Top 10 (* = pertinent)")
for rank, (doc_id, score) in enumerate(ranking[:10], 1):
    print(f"{rank:2d}. doc {doc_id:4d}  score={score:.4f} {'*' if doc_id in relevant else ''}")
found = [d for d, _ in ranking[:10] if d in relevant]
print(f"Documents pertinents dans le top 10 : {found}  ({len(found)}/10)")

# ============================================================
# 5. Sauvegarde
# ============================================================
out = ROOT_DIR / "results" / "results_BM25.pkl"
out.parent.mkdir(exist_ok=True)
with open(out, "wb") as f:
    pickle.dump(results, f)
print(f"\nClassements sauvegardés dans {out}")
