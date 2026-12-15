"""
LM unigramme avec lissage Add-1 (Laplace).
    P(t|d) = (tf(t,d) + 1) / (|d| + |V|)
    score  = somme des log P(t|d)
"""
import numpy as np


class Laplace:
    def __init__(self, index):
        self.doc_ids = index["doc_ids"]
        self.t2i = index["t2i"]
        self.tf = index["tf_raw"]
        self.dl = self.tf.sum(axis=1)
        self.V = self.tf.shape[1]                 # taille du vocabulaire

    def scores(self, q_tokens):
        N = len(self.doc_ids)
        # terme hors vocabulaire : même contribution pour tous les documents
        # (1 / (|d| + V)), conservé pour rester cohérent avec la formule
        s = np.zeros(N)
        for t in q_tokens:
            if t in self.t2i:
                tf_t = self.tf[:, self.t2i[t]]
            else:
                tf_t = 0
            s += np.log((tf_t + 1) / (self.dl + self.V))
        return s

    def rank(self, q_tokens):
        s = self.scores(q_tokens)
        order = np.argsort(-s, kind="stable")
        return [(self.doc_ids[i], float(s[i])) for i in order]