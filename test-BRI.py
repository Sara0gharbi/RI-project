"""Validation de bir.py : calcul indépendant (boucles explicites) + cohérence entre les deux modèles."""
import math, numpy as np
from preprocessing import build_index
from models.BIR.BIR import BIRWithRelevance, BIRWithoutRelevance

docs = {1: "heart disease blood pressure", 2: "lung cancer radiation therapy", 3: "blood glucose insulin diabetes",
        4: "heart blood pressure drugs", 5: "cancer therapy chemotherapy heart", 6: "blood test"}
idx = build_index(docs, tokenizer=lambda t: t.split())
q = ["heart", "blood", "pressure", "heart"]          # 'heart' répété : compte une seule fois
rels = {1: {1, 4}}
N = len(docs)
has = {d: set(t.split()) for d, t in docs.items()}
n = lambda t: sum(t in s for s in has.values())

# --- sans pertinence : w = log((N-n+0.5)/(n+0.5)) ---
exp = {d: sum(math.log((N - n(t) + .5) / (n(t) + .5)) for t in set(q) if t in has[d]) for d in docs}
got = BIRWithoutRelevance(idx).scores(q)
print("sans pertinence :", np.round(got, 4), "| écart max", np.abs(got - [exp[d] for d in docs]).max())

# --- avec pertinence ---
R = len(rels[1]); r = lambda t: sum(t in has[d] for d in rels[1])
w = lambda t: math.log(((r(t)+.5)/(R-r(t)+.5)) / ((n(t)-r(t)+.5)/(N-n(t)-R+r(t)+.5)))
exp = {d: sum(w(t) for t in set(q) if t in has[d]) for d in docs}
m = BIRWithRelevance(idx, rels)
got = m.scores(q, qid=1)
print("avec pertinence :", np.round(got, 4), "| écart max", np.abs(got - [exp[d] for d in docs]).max())
print("poids des termes :", {t: round(v, 4) for t, v in m.term_weights(q, qid=1).items()})

# --- cohérence : sans jugement (R=0, r=0) les deux modèles coïncident ---
same = np.allclose(BIRWithRelevance(idx, {}).scores(q, qid=99), BIRWithoutRelevance(idx).scores(q))
print("R=0 -> identique au modèle sans pertinence :", same)
print("classement avec pertinence :", [d for d, _ in m.rank(q, qid=1)])
print("classement sans pertinence :", [d for d, _ in BIRWithoutRelevance(idx).rank(q)])