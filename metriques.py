import numpy as np
import pandas as pd
from collections import defaultdict

# precision sur K niveau de documents , pour avoir la precision normal on choisi k maximum
def precision_at_k(retrieved, relevant, k):
    if k == 0:
        return 0.0
    return len(set(retrieved[:k]) & set(relevant)) / k

# rappel sur K niveau de documents , pour avoir le rappel normal on choisi un k maximum
def recall_at_k(retrieved, relevant, k):
    rel = set(relevant)
    if not rel:
        return 0.0
    return len(set(retrieved[:k]) & rel) / len(rel)

def f1_at_k(retrieved, relevant, k):
    """Return the harmonic mean of precision and recall at k."""
    precision = precision_at_k(retrieved, relevant, k)
    recall = recall_at_k(retrieved, relevant, k)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def average_precision(retrieved, relevant):
    """Return average precision for one ranked list."""
    relevant = set(relevant)
    if not relevant:
        return 0.0

    found = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            found += 1
            precision_sum += found / rank
    return precision_sum / len(relevant)


def mean_average_precision(rankings, relevant_by_query):
    """Return mean average precision across the query ids in rankings."""
    if not rankings:
        return 0.0
    return sum(
        average_precision(ranking, relevant_by_query.get(qid, set()))
        for qid, ranking in rankings.items()
    ) / len(rankings)


# les valeurs de la courbe precision rappel
def courbe_precision_rappel(retrieved, relevant):
    precisions = []
    rappels = []
    for k in range(5, 100, 20):
        rappels.append(recall_at_k(retrieved, relevant, k))
        precisions.append(precision_at_k(retrieved, relevant, k))
    return precisions, rappels
