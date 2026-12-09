# Information Retrieval Project – MEDLINE Evaluation

This project implements several Information Retrieval (IR) models and evaluates them on the
standard **MEDLINE** test collection (1,033 abstracts, 30 queries, relevance judgments).
Every model uses the **same preprocessing pipeline**, so that the comparison is fair.

## Team

| Role | Name | Contribution |
|------|------|--------------|
| Leader | _…_ | _…_ |
| Member | _…_ | _…_ |

## Project structure

```
Projet_RI/
├── data/                     # MEDLINE collection (to be placed here)
│   ├── MED.ALL               # 1,033 documents
│   ├── MED.QRY               # 30 queries
│   └── MED.REL               # relevance judgments (qrels)
│
├── results/                  # generated files
│   ├── index.pkl             # index + preprocessed queries + qrels
│   ├── results_VSM_LSI.pkl   # rankings of VSM and LSI
│   └── results_BIR.pkl       # rankings of the two BIR variants
│
├── models/
│   ├── VSM_LSI/
│   │   ├── model.py          # VSM and LSI classes
│   │   ├── run_models.py     # runs VSM + LSI on all queries
│   │   └── test_models.py    # validation on the course examples
│   └── BIR/
│       ├── BIR.py            # BIRWithRelevance / BIRWithoutRelevance
│       ├── run_bir.py        # runs both BIR variants on all queries
│       └── test_bir.py       # validation against an independent computation
│
├── preprocessing.py          # reading files, tokenization, stemming, weighting, index
├── test_dataset.py           # dataset sanity checks
└── README.md
```

## Installation

Python 3.10+ is recommended.

```bash
pip install numpy nltk
```

The English stop-word list is downloaded automatically by `preprocessing.py` on the first run.

## Usage

Always run the commands **from the project root**, in this order:

```bash
# 1. Build the index (reads data/, writes results/index.pkl)
python preprocessing.py

# 2. Run the models (each reads results/index.pkl and writes its own .pkl)
python models/VSM_LSI/run_models.py
python models/BIR/run_bir.py

# 3. (optional) Validate the implementations
python models/VSM_LSI/test_models.py
python models/BIR/test_bir.py
```

Each `run_*.py` script prints the mean P@10 as a quick sanity check and the top-10 results of
the first query (`*` marks a relevant document).

## Preprocessing pipeline

1. Read `MED.ALL`, `MED.QRY` and `MED.REL`.
2. Tokenization with the regular expression defined in the previous labs (NLTK `RegexpTokenizer`).
3. Lowercasing.
4. English stop-word removal.
5. Porter stemming.
6. Term weighting:
   - raw term frequency `freq(t,d)`,
   - normalized TF: `tf(t,d) = freq(t,d) / max_freq(d)`,
   - IDF from the course: `idf(t) = log(N / n_t + 1)` where `n_t` is the number of documents containing `t`,
   - TF-IDF: `w(t,d) = tf(t,d) × idf(t)`.
7. Data structures stored in `results/index.pkl`: document–term matrix (raw TF and TF-IDF),
   inverted index (`term → {doc_id: (tf, tf-idf)}`), vocabulary, document frequencies.

## Implemented models

Query weights are binary (1 if the term is in the query). All models return the **full ranking**
of the collection as a list of `(doc_id, score)`, sorted by decreasing score (stable sort:
ties keep the document-id order).

### 1. Vector Space Model (cosine)
```
RSV(q,d) = Σ w(t,d)·w(t,q) / ( ||d|| · ||q|| )
```
The other measures of the course (inner product, Dice, Jaccard) are also available through
`VSM.scores(tokens, measure=...)`.

### 2. Latent Semantic Indexing (k = 100)
Truncated SVD of the term–document matrix: `W ≈ T_k S_k D_k`. A query is projected with
`q_new = qᵀ T_k S_k⁻¹`.
- `mode="cosine"` (default): cosine similarity in the concept space.
- `mode="course"`: formula of the course, `sim = q_new · S_k² · D_k`.

### 3. Classic BIR – without relevance data
Croft & Harper assumption: `p_i = 0.5`, `q_i = n_i / N`.
```
RSV(q,d) = Σ_{t_i ∈ q∩d} log( (N − n_i + 0.5) / (n_i + 0.5) )
```

### 4. Classic BIR – with relevance data
Estimators: `p_i = r_i / R`, `q_i = (n_i − r_i) / (N − R)`, with smoothing (+0.5).
```
RSV(q,d) = Σ_{t_i ∈ q∩d} log( [(r_i+0.5)/(R−r_i+0.5)] / [(n_i−r_i+0.5)/(N−n_i−R+r_i+0.5)] )
```
`N`: number of documents · `n_i`: documents containing `t_i` · `R`: relevant documents for the
query · `r_i`: relevant documents containing `t_i`.

Both BIR variants are binary: only the presence of a term counts. The smoothing-free versions
are available with `smoothing=False`.

## Output format

Each `results_*.pkl` file is a dictionary:

```python
{ "MODEL_NAME": { qid: [(doc_id, score), (doc_id, score), ...], ... }, ... }
```

Example of use:

```python
import pickle
res = pickle.load(open("results/results_BIR.pkl", "rb"))
res["BIR_avec_pertinence"][1][:10]      # top 10 documents of query 1
```

## Design choices and caveats

- **BIR with relevance data** uses all the judgments of `MED.REL` for the evaluated query, as
  required by the lab. The model therefore "sees" the judgments that are also used for the
  evaluation, so its scores are **optimistic** and must be interpreted with this in mind.
- **BIR without relevance data** gives the same score to all documents that contain the same
  query terms, hence many ties.
- A term occurring in more than half of the documents gets a **negative** weight in the BIR
  formulas; this is the expected behavior of the course formulas.
- The base of the logarithm in the IDF only rescales the weights; it does not change the
  cosine-based rankings.
- The slide of the LSI exercise contains small numerical inconsistencies (σ₁ = 4.0989 and the
  sign of one coefficient of `D`); the code reproduces the correct values and the same ranking.

## Roadmap

- [x] Preprocessing and indexing
- [x] Vector Space Model, LSI (k = 100)
- [x] Classic BIR with / without relevance data
- [ ] Extended BIR with / without relevance data
- [ ] BM25 (k₁ = 1.2, b = 0.75)
- [ ] Language models: MLE, Laplace, Jelinek–Mercer (λ = 0.2), Dirichlet
- [ ] Evaluation: P, R, F1, P@5, P@10, R-Precision, RR, DCG@20, nDCG@20, MAP, interpolated MAP,
      precision–recall and interpolated curves, Gain (%) on queries 1–10
- [ ] User interface (Streamlit)
- [ ] Final report (10–20 pages)
- [ ] _(Bonus)_ Learning to Rank

## References

- MEDLINE test collection: <http://ir.dcs.gla.ac.uk/resources/test_collections/medl/>
- Course notes: Chapter 4 (Boolean and vector models), Chapter 5 (LSI), Chapter 6 (probabilistic models).