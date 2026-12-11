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

# les valeurs de la courbe precision rappel
def courbe_precision_rappel(retrieved, relevant):
    precisions = []
    rappels = []
    for k in range(5, 100, 20):
        rappels.append(recall_at_k(retrieved, relevant, k))
        precisions.append(precision_at_k(retrieved, relevant, k))
    return precisions, rappels
