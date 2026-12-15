import pickle
from pathlib import Path
from Laplace import Laplace

ROOT_DIR = Path(__file__).resolve().parents[2]
with open(ROOT_DIR / "results" / "index.pkl", "rb") as f:
    data = pickle.load(f)
index, q_proc = data["index"], data["q_proc"]

model = Laplace(index)
results = {"LM_Laplace": {qid: model.rank(toks) for qid, toks in q_proc.items()}}

with open(ROOT_DIR / "results" / "results_Laplace.pkl", "wb") as f:
    pickle.dump(results, f)
print("Sauvegardé dans results/results_Laplace.pkl")