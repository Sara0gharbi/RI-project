import re, math, pickle
from collections import defaultdict, Counter
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import RegexpTokenizer

nltk.download("stopwords", quiet=True)

STOP = set(stopwords.words("english"))
STEM = PorterStemmer()
# Remplacez par l'expression régulière utilisée dans vos labs précédents
# TOKEN_RE = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*")
TOKEN_RE = RegexpTokenizer(r"(?:[A-Z]\.)+|\d+(?:\.\d+)?[A-Za-z]*|[A-Za-z]+(?:[-'][A-Za-z]+)*|\w+|\.{3}")
# ---------- 1. Lecture des fichiers ----------
def read_med_all(path):
    """MED.ALL : .I id / .W texte"""
    docs, cur, field = {}, None, None
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(".I"):
                cur = int(line.split()[1]); docs[cur] = ""; field = None
            elif line.startswith(".W"):
                field = "W"
            elif line.startswith("."):
                field = None
            elif field == "W" and cur is not None:
                docs[cur] += line + " "
    return docs


def read_med_qry(path):
    return read_med_all(path)          # même format (.I / .W)


def read_med_rel(path):
    """MED.REL : 'qid 0 docid 1' -> {qid: set(docids)}"""
    rel = defaultdict(set)
    with open(path, encoding="latin-1") as f:
        for line in f:
            p = line.split()
            if len(p) >= 3:
                rel[int(p[0])].add(int(p[2]))
    return dict(rel)


# ---------- 2-4. Tokenisation, stop words, stemming ----------
# def preprocess(text):
#     tokens = [t.lower() for t in TOKEN_RE.findall(text)]
#     tokens = [t for t in tokens if t not in STOP]
#     return [STEM.stem(t) for t in tokens]
def preprocess(text):

    # 1. Tokenization
    tokens = TOKEN_RE.tokenize(text)

    # 2. Lowercase normalization
    tokens = [t.lower() for t in tokens]

    # 3. Stopwords removal
    tokens = [t for t in tokens if t not in STOP]

    # 4. Stemming
    tokens = [STEM.stem(t) for t in tokens]

    return tokens

# ---------- 5-6. Poids, matrice doc-terme, index inversé ----------
def build_index(docs , tokenizer=preprocess):
    doc_ids = sorted(docs)
    proc = {d: tokenizer(docs[d]) for d in doc_ids}
    vocab = sorted({t for toks in proc.values() for t in toks})
    t2i = {t: i for i, t in enumerate(vocab)}
    N = len(doc_ids)

    # Fréquences brutes (Document-Term Matrix)
    tf_raw = np.zeros((N, len(vocab)))
    for r, d in enumerate(doc_ids):
        for t, c in Counter(proc[d]).items():
            tf_raw[r, t2i[t]] = c

    df = (tf_raw > 0).sum(axis=0)
    # IDF : adaptez à la formule de votre cours (ici log10(N/df))
    idf = np.log(1 + N / df)
    # TF normalisé par le max du document (variante courante du cours)
    max_tf = tf_raw.max(axis=1, keepdims=True)
    max_tf[max_tf == 0] = 1
    tf = tf_raw / max_tf
    tfidf = tf * idf

    # Index inversé : terme -> {doc_id: (tf_brut, poids tf-idf)}
    inverted = defaultdict(dict)
    for r, d in enumerate(doc_ids):
        for c in np.nonzero(tf_raw[r])[0]:
            inverted[vocab[c]][d] = (int(tf_raw[r, c]), float(tfidf[r, c]))

    return dict(doc_ids=doc_ids, vocab=vocab, t2i=t2i, tf_raw=tf_raw,
                tf=tf, df=df, idf=idf, tfidf=tfidf,
                inverted=dict(inverted), proc=proc)


if __name__ == "__main__":
    docs = read_med_all("dataset/MED.ALL")
    qrys = read_med_qry("dataset/MED.QRY")
    rels = read_med_rel("dataset/MED.REL")
    index = build_index(docs)
    q_proc = {q: preprocess(t) for q, t in qrys.items()}

    print(f"Documents : {len(docs)} | Requêtes : {len(qrys)} | Jugements : {len(rels)}")
    print(f"Taille du vocabulaire : {len(index['vocab'])}")
    print(f"Matrice doc-terme : {index['tf_raw'].shape}")

    with open("results/index.pkl", "wb") as f:
        pickle.dump(dict(index=index, queries=qrys, q_proc=q_proc, rels=rels), f)
    print("Index sauvegardé dans index.pkl")