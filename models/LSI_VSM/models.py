"""
Modèles de recherche : Vector Space Model (Chap. 4) et LSI (Chap. 5).
Chaque modèle expose  .scores(q_tokens) -> np.array (un score par document)
et                    .rank(q_tokens)   -> [(doc_id, score), ...] trié décroissant.
"""
import numpy as np


def query_vector(q_tokens, t2i):
    """Poids de requête binaire (cours) : 1 si le terme est dans la requête, 0 sinon."""
    q = np.zeros(len(t2i))
    for t in set(q_tokens):
        if t in t2i:
            q[t2i[t]] = 1.0
    return q


class _Base:
    def __init__(self, index):
        self.doc_ids = index["doc_ids"]
        self.t2i = index["t2i"]

    def rank(self, q_tokens, **kw):
        s = self.scores(q_tokens, **kw)
        order = np.argsort(-s, kind="stable")        # tri stable : ex-aequo gardent l'ordre des ids
        return [(self.doc_ids[i], float(s[i])) for i in order]


# =====================================================================
# 1) Modèle vectoriel (VSM)
# =====================================================================
class VSM(_Base):
    """
    RSV(d,q) = sum(w_id * w_iq) / (||d|| * ||q||)       (cosinus)
    Poids document : TF-IDF du cours ; poids requête : binaire.
    Les 3 autres mesures du cours sont aussi disponibles (inner, dice, jaccard).
    """
    def __init__(self, index):
        super().__init__(index)
        self.W = index["tfidf"]                       # (N docs x M termes)
        self.dd = (self.W ** 2).sum(axis=1)           # ||d||^2

    def scores(self, q_tokens, measure="cosine"):
        q = query_vector(q_tokens, self.t2i)
        dot = self.W @ q
        qq = (q ** 2).sum()
        if measure == "inner":
            return dot
        if measure == "dice":
            return np.divide(2 * dot, self.dd + qq, out=np.zeros_like(dot), where=(self.dd + qq) > 0)
        if measure == "jaccard":
            den = self.dd + qq - dot
            return np.divide(dot, den, out=np.zeros_like(dot), where=den > 0)
        den = np.sqrt(self.dd) * np.sqrt(qq)          # cosinus
        return np.divide(dot, den, out=np.zeros_like(dot), where=den > 0)


# =====================================================================
# 2) LSI
# =====================================================================
class LSI(_Base):
    """
    W (t x d) = T S D   ->   SVD réduite : W_k = T_k S_k D_k
    Projection de la requête : q_new = q^T T_k S_k^-1
    Appariement :
      mode="course" : sim = q_new . S_k^2 . D_k         (formule du cours, produit scalaire)
      mode="cosine" : cosinus entre q_new S_k et les colonnes de S_k D_k
                      (même espace que 'course', mais normalisé -> évite le biais de longueur ;
                       c'est ce que demande la question 5 de l'exercice du cours)
    """
    def __init__(self, index, k=100):
        super().__init__(index)
        W = index["tfidf"].T                          # termes x documents
        T, s, Dt = np.linalg.svd(W, full_matrices=False)
        k = min(k, int((s > 1e-10).sum()))
        self.k = k
        self.Tk, self.Sk, self.Dk = T[:, :k], s[:k], Dt[:k, :]   # (t,k) (k,) (k,d)

    def project(self, q_tokens):
        q = query_vector(q_tokens, self.t2i)
        return (q @ self.Tk) / self.Sk                # q_new = q^T T S^-1

    def scores(self, q_tokens, mode="cosine"):
        qn = self.project(q_tokens)
        if mode == "course":
            return (qn * self.Sk ** 2) @ self.Dk
        a = qn * self.Sk                              # requête dans l'espace des concepts
        B = self.Sk[:, None] * self.Dk                # documents (k x d)
        den = np.linalg.norm(a) * np.linalg.norm(B, axis=0)
        num = a @ B
        return np.divide(num, den, out=np.zeros_like(num), where=den > 0)