"""
Classic Binary Independence Model (BIR) - Chapitre 6 du cours (diapos 24 à 37).

Deux classes séparées, même interface que VSM / LSI (models.py) :
    BIRWithRelevance(index, rels)      -> .scores(q_tokens, qid) / .rank(q_tokens, qid=...)
    BIRWithoutRelevance(index)         -> .scores(q_tokens)      / .rank(q_tokens)

Notations du cours :
    N   : nombre de documents de la collection
    n_i : nombre de documents contenant le terme t_i            (index["df"])
    R   : nombre de documents pertinents pour la requête
    r_i : nombre de documents pertinents contenant le terme t_i
    x_i : 1 si t_i est dans le document, 0 sinon (vecteur binaire)

RSV(q,d) = somme, sur les termes t_i de q ∩ d, du poids w_i du terme.
Le modèle est binaire : seule la PRÉSENCE du terme compte, pas sa fréquence.
"""
import numpy as np
# from models import _Base

class _Base:
    def __init__(self, index):
        self.doc_ids = index["doc_ids"]
        self.t2i = index["t2i"]

    def rank(self, q_tokens, **kw):
        s = self.scores(q_tokens, **kw)
        order = np.argsort(-s, kind="stable")        # tri stable : ex-aequo gardent l'ordre des ids
        return [(self.doc_ids[i], float(s[i])) for i in order]

class _BIR(_Base):
    """Base commune : matrice binaire documents x termes et sommation des poids."""

    def __init__(self, index, smoothing=True):
        super().__init__(index)
        self.N = len(index["doc_ids"])
        self.n = index["df"].astype(float)            # n_i
        self.B = (index["tf_raw"] > 0).astype(float)  # x_i : présence/absence (BIR = binaire)
        self.pos = {d: k for k, d in enumerate(self.doc_ids)}   # doc_id -> ligne
        self.smoothing = smoothing                    # True : +0.5 (diapos 33 et 36)

    def _query_terms(self, q_tokens):
        """Termes distincts de la requête présents dans le vocabulaire (indices de colonnes)."""
        return sorted({self.t2i[t] for t in q_tokens if t in self.t2i})

    @staticmethod
    def _safe_log(ratio):
        """Version sans lissage : un rapport <= 0 (log impossible) donne un poids nul."""
        out = np.zeros_like(ratio)
        ok = ratio > 0
        out[ok] = np.log(ratio[ok])
        return out

    def _weights(self, cols, **kw):                   # redéfini dans chaque sous-classe
        raise NotImplementedError

    def scores(self, q_tokens, **kw):
        cols = self._query_terms(q_tokens)
        if not cols:
            return np.zeros(self.N)
        w = self._weights(cols, **kw)                 # poids w_i de chaque terme de la requête
        # RSV(q,d) = sum_{i in q∩d} w_i  =  sum_i x_i * w_i  (x_i vaut 0 si le terme est absent)
        return self.B[:, cols] @ w

    def term_weights(self, q_tokens, **kw):
        """Poids w_i de chaque terme de la requête (utile pour le rapport / l'interface)."""
        cols = self._query_terms(q_tokens)
        vocab = self.t2i
        inv = {c: t for t, c in vocab.items()}
        return {inv[c]: float(w) for c, w in zip(cols, self._weights(cols, **kw))}


# =====================================================================
# 1) BIR SANS données de pertinence  (diapos 34-36, Croft & Harper 1979)
# =====================================================================
class BIRWithoutRelevance(_BIR):
    """
    Hypothèse : p_i = 0.5  et  q_i = n_i / N     (donc r_i = 0, R = 0)

    Formule de base :   w_i = log [ p_i (1 - q_i) / ( q_i (1 - p_i) ) ]
    Après substitution: w_i = log [ (N - n_i) / n_i ]                     (diapo 35)
    Avec lissage 0.5  : w_i = log [ (N - n_i + 0.5) / (n_i + 0.5) ]       (diapo 36)
    """
    def _weights(self, cols):
        n = self.n[cols]
        if self.smoothing:
            return np.log((self.N - n + 0.5) / (n + 0.5))
        return self._safe_log((self.N - n) / n)


# =====================================================================
# 2) BIR AVEC données de pertinence  (diapos 30-33)
# =====================================================================
class BIRWithRelevance(_BIR):
    """
    Estimateurs :  p_i = r_i / R         q_i = (n_i - r_i) / (N - R)

    Après substitution dans log[ p(1-q) / (q(1-p)) ]            (diapo 32) :
        w_i = log [ ( r_i/(R-r_i) ) / ( (n_i-r_i)/(N-n_i-R+r_i) ) ]
    Avec lissage 0.5                                             (diapo 33) :
        w_i = log [ ((r_i+0.5)/(R-r_i+0.5)) / ((n_i-r_i+0.5)/(N-n_i-R+r_i+0.5)) ]

    rels : {qid: set(doc_ids pertinents)}  (MED.REL)
    """
    def __init__(self, index, rels, smoothing=True):
        super().__init__(index, smoothing)
        self.rels = rels

    def relevance_counts(self, cols, qid):
        """Retourne R et le vecteur r_i pour les termes `cols` de la requête qid."""
        rel_rows = [self.pos[d] for d in self.rels.get(qid, ()) if d in self.pos]
        R = len(rel_rows)
        # r_i = nombre de documents pertinents qui contiennent t_i
        r = self.B[np.ix_(rel_rows, cols)].sum(axis=0) if R else np.zeros(len(cols))
        return R, r

    def _weights(self, cols, qid=None):
        if qid is None:
            raise ValueError("BIRWithRelevance a besoin de qid (identifiant de la requête dans MED.REL)")
        N, n = self.N, self.n[cols]
        R, r = self.relevance_counts(cols, qid)
        if self.smoothing:
            num = (r + 0.5) / (R - r + 0.5)
            den = (n - r + 0.5) / (N - n - R + r + 0.5)
            return np.log(num / den)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = (r / (R - r)) / ((n - r) / (N - n - R + r))
        ratio = np.where(np.isfinite(ratio), ratio, 0.0)
        return self._safe_log(ratio)