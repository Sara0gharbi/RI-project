"""
Modèle de langue unigramme avec lissage de Dirichlet (Chapitre 9 du cours).

    P(w|d) = ( tf(w,d) + mu * P(w|C) ) / ( |d| + mu )
    P(w|C) = cf(w) / |C|                     (fréquence du terme dans toute la collection)
    mu     = 0.3 * Navg                      (formule du Lab 4, Navg = longueur moyenne des documents)
    score  = log P(q|d) = somme des log P(w|d)   (log-domaine : évite l'underflow)

    tf(w,d) : fréquence brute du terme dans le document   (index["tf_raw"])
    |d|     : nombre de termes du document après prétraitement

Interface identique aux autres modèles : scores(q_tokens) / rank(q_tokens).
Les termes de la requête absents de la collection sont ignorés (P(w|C) = 0 pour tous
les documents : ils ne permettent pas de les départager), comme dans Jelinek-Mercer.
"""
import numpy as np


class Dirichlet:
    def __init__(self, index, mu=None, mu_factor=0.3):
        self.doc_ids = index["doc_ids"]
        self.t2i = index["t2i"]
        self.tf = np.asarray(index["tf_raw"], dtype=float)   # documents x termes

        self.dl = self.tf.sum(axis=1)                         # |d|
        self.collection_length = self.dl.sum()                # |C|
        self.avdl = self.dl.mean()                            # Navg
        self.cf = self.tf.sum(axis=0)                         # cf(w, C)
        self.collection_prob = self.cf / self.collection_length

        self.mu = float(mu) if mu is not None else mu_factor * self.avdl
        if self.mu <= 0:
            raise ValueError("mu doit être > 0")

    def scores(self, q_tokens):
        """log P(q|d) pour chaque document, dans l'ordre de index['doc_ids']."""
        scores = np.zeros(len(self.doc_ids))
        for token in q_tokens:                                # un terme répété compte plusieurs fois
            j = self.t2i.get(token)
            if j is None:
                continue                                      # hors vocabulaire : ignoré
            p = (self.tf[:, j] + self.mu * self.collection_prob[j]) / (self.dl + self.mu)
            scores += np.log(p)                               # p > 0 car cf(w) >= 1
        return scores

    def rank(self, q_tokens):
        """[(doc_id, score), ...] trié par score décroissant (tri stable)."""
        s = self.scores(q_tokens)
        order = np.argsort(-s, kind="stable")
        return [(self.doc_ids[i], float(s[i])) for i in order]