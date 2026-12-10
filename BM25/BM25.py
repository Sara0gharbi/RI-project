"""
Modèle BM25 (k1 = 1.2, b = 0.75) - Chapitre 6 du cours, diapo 44 ("Forme finale du modèle BM25").

                         N - n_i + 0.5        (k1 + 1) * tf_i
RSV(q,d) = SOMME_{i in q} log ------------- x -------------------------------------
                          n_i + 0.5          k1 * ((1-b) + b * dl/avdl) + tf_i

Notations du cours :
    N     : nombre total de documents                         (len(index["doc_ids"]))
    n_i   : nombre de documents contenant le terme t_i        (index["df"])
    tf_i  : fréquence RÉELLE du terme t_i dans le document    (index["tf_raw"])
    dl    : longueur du document  (nombre de termes indexés, après prétraitement)
    avdl  : longueur moyenne des documents
    k1    : saturation de la fréquence du terme  (1.2)
    b     : normalisation par la longueur        (0.75)

Contrairement au BIR (présence / absence), BM25 utilise la fréquence réelle tf_i.
Aucun jugement de pertinence (MED.REL) n'est utilisé : BM25 ne dépend que de l'index et de la requête.
"""
import numpy as np


class _Base:
    """Même base que VSM_LSI/model.py et BIR/BIR.py : stocke les ids et fournit rank()."""
    def __init__(self, index):
        self.doc_ids = index["doc_ids"]
        self.t2i = index["t2i"]

    def rank(self, q_tokens, **kw):
        s = self.scores(q_tokens, **kw)
        order = np.argsort(-s, kind="stable")        # tri stable : ex-aequo gardent l'ordre des ids
        return [(self.doc_ids[i], float(s[i])) for i in order]


class BM25(_Base):
    def __init__(self, index, k1=1.2, b=0.75):
        super().__init__(index)
        self.k1, self.b = k1, b

        N = len(index["doc_ids"])
        n = index["df"].astype(float)                     # n_i
        self.tf = index["tf_raw"]                         # tf_i : fréquences réelles (docs x termes)

        # Longueur des documents : somme des fréquences de la ligne = nombre de termes indexés
        self.dl = self.tf.sum(axis=1)                     # dl
        self.avdl = self.dl.mean()                        # avdl

        # IDF probabiliste du cours : log( (N - n_i + 0.5) / (n_i + 0.5) )   (peut être < 0 si n_i > N/2)
        self.idf = np.log((N - n + 0.5) / (n + 0.5))

        # Dénominateur partiel k1 * ((1-b) + b * dl/avdl) : une valeur par document
        self.norm = k1 * ((1 - b) + b * self.dl / self.avdl)

    def _query_terms(self, q_tokens):
        """Termes distincts de la requête présents dans le vocabulaire (indices de colonnes)."""
        return sorted({self.t2i[t] for t in q_tokens if t in self.t2i})

    def scores(self, q_tokens):
        cols = self._query_terms(q_tokens)
        if not cols:
            return np.zeros(len(self.doc_ids))
        tf = self.tf[:, cols]                                           # tf_i  (docs x termes de q)
        # (k1+1)*tf / (k1*((1-b)+b*dl/avdl) + tf)  ; vaut 0 quand tf = 0
        sat = (self.k1 + 1) * tf / (self.norm[:, None] + tf)
        return sat @ self.idf[cols]                                     # somme pondérée par l'IDF

    def term_weights(self, q_tokens):
        """IDF probabiliste de chaque terme de la requête (utile pour le rapport / l'interface)."""
        inv = {c: t for t, c in self.t2i.items()}
        return {inv[c]: float(self.idf[c]) for c in self._query_terms(q_tokens)}
