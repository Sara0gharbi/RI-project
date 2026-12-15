import numpy as np

class Laplace:
    def __init__(self, index):
        self.docs_ids = index["doc_ids"]
        self.t2i = index["t2i"]
        self.tf = np.asarray(index["tf_raw"], dtype=float) 

        self.doc_lengths=self.tf.sum(axis=1) # |d|
        self.vocab_size=len(self.t2i) # |V| taille du vocabulaire

    def scores(self, q_tokens):
        """Calcule log P(q | d) pour chaque document dans l'ordre de doc_ids."""
        n_docs = len(self.docs_ids)
        scores = np.zeros(n_docs, dtype=float) 
        denominators = self.doc_lengths + self.vocab_size
        #shape : un vecteur de taills n_doc, chaque el est la somme de |d| + |v|
        for token in q_tokens:
            term_idx = self.t2i.get(token)
            if term_idx is None: #le terme n'existe pas ds le vocab 
                continue # ignorer et aller a la prochaine iter

            numerators = self.tf[:, term_idx] + 1.0
            probabilities = numerators / denominators 
            scores += np.log(probabilities)
        return scores

    def rank(self, q_tokens):
       #retourne [(doc_id, score), ...] trié par score décroissant
       scores = self.scores(q_tokens) #retourne un vecteur de scores pour chaque doc
       order=np.argsort(-scores, kind="stable") #retourne les indices, le signe - pour l'ordre decr
       return [(self.docs_ids[i], float(scores[i])) for i in order]

    