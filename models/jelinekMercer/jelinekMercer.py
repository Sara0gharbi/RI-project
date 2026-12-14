"""
Jelinek-Mercer language model for information retrieval.

Document term probabilities are interpolated with collection probabilities:

    P(w | d) = lam * P_ML(w | d) + (1 - lam) * P_ML(w | C)

The model uses log query likelihood scores and exposes the same
scores(q_tokens) / rank(q_tokens) interface as the other retrieval models.
"""
import numpy as np


class JelinekMercer:
    def __init__(self, index, lam=0.2):
        if not 0.0 <= lam <= 1.0:
            raise ValueError("lam must be between 0 and 1")

        self.doc_ids = index["doc_ids"]
        self.t2i = index["t2i"]
        self.lam = float(lam)

        self.tf = np.asarray(index["tf_raw"], dtype=float)
        self.doc_lengths = self.tf.sum(axis=1)
        collection_length = self.doc_lengths.sum()
        if collection_length:
            self.collection_prob = self.tf.sum(axis=0) / collection_length
        else:
            self.collection_prob = np.zeros(self.tf.shape[1], dtype=float)

    def scores(self, q_tokens):
        """Return log P(Q | d) for each document, in index document order."""
        scores = np.zeros(len(self.doc_ids), dtype=float)

        for token in q_tokens:
            term_index = self.t2i.get(token)
            if term_index is None:
                # Out-of-vocabulary terms cannot distinguish documents.
                continue

            doc_prob = np.divide(
                self.tf[:, term_index],
                self.doc_lengths,
                out=np.zeros_like(self.doc_lengths),
                where=self.doc_lengths > 0,
            )
            probability = (
                self.lam * doc_prob
                + (1.0 - self.lam) * self.collection_prob[term_index]
            )
            log_probability = np.full(len(self.doc_ids), -np.inf, dtype=float)
            np.log(probability, out=log_probability, where=probability > 0)
            scores += log_probability

        return scores

    def rank(self, q_tokens):
        """Return (document id, log query-likelihood) pairs, best first."""
        scores = self.scores(q_tokens)
        order = np.argsort(-scores, kind="stable")
        return [(self.doc_ids[i], float(scores[i])) for i in order]