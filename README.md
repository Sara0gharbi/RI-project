# Information Retrieval Project – MEDLINE Evaluation

USTHB – Faculty of Computer Science · Information Retrieval · M2 SII · 2026/2027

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
├── dataset/                  # MEDLINE collection
│   ├── MED.ALL               # 1,033 documents
│   ├── MED.QRY               # 30 queries
│   └── MED.REL               # relevance judgments (qrels)
│
├── results/                  # generated files
│   ├── index.pkl             # index + preprocessed queries + qrels
│   ├── results_LSI_VSM.pkl   # rankings of VSM and LSI
│   ├── results_BIR.pkl       # rankings of the two BIR variants
│   └── results_BM25.pkl      # rankings of BM25
│
├── models/
│   ├── VSM_LSI/
│   │   ├── models.py         # VSM and LSI classes
│   │   ├── run_models.py     # runs VSM + LSI on all queries
│   ├── BIR/
│   │   ├── BIR.py            # BIRWithRelevance / BIRWithoutRelevance
│   │   └── run-BIR.py        # runs both BIR variants on all queries
│   ├── extendedBir/
│   │   └── extendedBir.py    # ExtendedBIRWithoutRelevance / ExtendedBIRWithRelevance
│   │                         # + runs both variants on all queries (P@10, top 10 of one query)
│   ├── BM25/
│       ├── BM25.py           # BM25 class (k1 = 1.2, b = 0.75)
│       ├── run_BM25.py       # runs BM25 on all queries, detailed top 10 of one query
│       └── __init__.py
│   ├── MLE/
│   │   ├── MLE.py            # maximum-likelihood language model
│   │   └── run_MLE.py        # runs MLE on all queries
│   └── jelinekMercer/
│       └── jelinekMercer.py  # Jelinek–Mercer (lambda)
│
├── main.py                   # Streamlit interface
├── metriques.py              # precision, recall, F1, MAP and PR-curve helpers
├── preprocessing.py          # reading files, tokenization, stemming, weighting, index
├── test_dataset.py           # dataset sanity checks
└── README.md
```

## Installation

Python 3.10+ is recommended.

```bash
pip install numpy pandas matplotlib nltk streamlit
```

The English stop-word list is downloaded automatically by `preprocessing.py` on the first run.

## Usage

Always run the commands **from the project root**, in this order:

```bash
# 1. Build the index (reads dataset/, writes results/index.pkl)
python preprocessing.py

# 2. Run the models (each reads results/index.pkl and writes its own .pkl)
python models/VSM_LSI/run_models.py
python models/BIR/run-BIR.py
python models/extendedBir/extendedBir.py    # add  --qid 5  to see the top 10 of query 5
python models/BM25/run_BM25.py              # add  --qid 5  to see the top 10 of query 5
python models/MLE/run_MLE.py

# 3. Launch the interactive Streamlit interface
streamlit run main.py

# 4. (optional) Validate the implementations
python test_dataset.py
python test-BRI.py
```

On Windows, the same commands work with backslashes, e.g.
`python models\extendedBir\extendedBir.py --qid 5`.

Each `run_*.py` script prints the mean P@10 as a quick sanity check and the top-10 results of
a query (`*` marks a relevant document). `run_BM25.py` and `extendedBir.py` also print the number
of indexed documents, the number of processed queries, the score of each of the top-10 documents
and the list of relevant documents found among them; the query shown is the first one by default
and can be chosen with `--qid`. `extendedBir.py` ends with a comparison of the mean P@10 of its two
variants.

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

### 5. Extended BIR – without / with relevance data
The extended model keeps the probabilistic weight of the classic BIR and multiplies it by the
weight of the term in the document and in the query. The form of the formulas is the one of the
lab script `extendedBir.py`, applied to `results/index.pkl`.

Without relevance data (`ExtendedBIRWithoutRelevance`):
```
RSV(q,d_j) = Σ_{t_i ∈ q∩d_j} w_ij · qtf_i · log( (N − n_i + 0.5) / (n_i + 0.5) )
```

With relevance data (`ExtendedBIRWithRelevance`):
```
RSV(q,d_j) = Σ_{t_i ∈ q∩d_j} w_ij · qtf_i · log( [(r_i+0.5)/(R−r_i+0.5)] / [(n_i−r_i+0.5)/(N−n_i−R+r_i+0.5)] )
```
`w_ij`: TF-IDF weight of `t_i` in `d_j` (`index["tfidf"]`) · `qtf_i`: binary query weight (1 if
`t_i` is in the query) · `N`, `n_i`, `R`, `r_i`: same meaning as in the classic BIR (`n_i` comes
from `index["df"]`). Unlike the classic BIR, which only adds the weight of each term present in
the document, the extended model takes the importance of the term in the document into account.

The variant without relevance data never uses `MED.REL` to compute its scores. The variant with
relevance data recomputes `R` and `r_i` for each query from the judgments of that query only.

### 6. BM25 (k₁ = 1.2, b = 0.75)
Formula of the course (Chapter 6, "final form of BM25"):
```
RSV(q,d) = Σ_{i∈q} log( (N − n_i + 0.5) / (n_i + 0.5) ) × (k₁+1)·tf_i / ( k₁·((1−b) + b·dl/avdl) + tf_i )
```
`tf_i`: **real** frequency of `t_i` in the document (`tf_raw`), unlike the BIR which only uses
presence/absence · `dl`: document length · `avdl`: average document length · `k₁`: term-frequency
saturation · `b`: length normalization. BM25 never uses `MED.REL` to compute its scores.

### 7. Language models

#### MLE (maximum-likelihood estimation)
The MLE model estimates a document term probability without smoothing:
```
P(t|d) = tf(t,d) / |d|
P(q|d) = Π_{t∈q} P(t|d)
score(q,d) = Σ_{t∈q} log P(t|d)
```
Repeated query terms are repeated in the score sum. A query term with zero probability in a
document produces `-inf`; `MLE.rank()` excludes these documents from the returned ranking.

#### Jelinek–Mercer
Jelinek–Mercer interpolates maximum-likelihood probabilities in the document and collection:
```
P(w|d) = λ P_ML(w|d) + (1-λ) P_ML(w|C)
```
The implemented and UI-selected configuration uses `λ = 0.2`. Unlike MLE, this smoothing keeps
out-of-vocabulary query terms neutral: terms absent from the collection do not affect the score.

## Streamlit interface

The interface is started with `streamlit run main.py`. It provides five evaluation modes:

- **Résultats d'une requête**: ranked documents, scores, relevance labels and document excerpts.
- **Métriques d'une requête**: P@k, R@k and F1@k for a selected model and query.
- **Courbes Précision–Rappel**: compare one or more models on one query.
- **Comparaison globale (30 requêtes)**: mean P@k, R@k and F1@k, plus MAP across all MEDLINE queries.
- **Gain (%) – nDCG@20, requêtes 1–10**: reserved interface mode; nDCG/gain computation is not yet implemented.

The following nine model entries are available from the shared model registry:

| UI model | Implementation |
|---|---|
| Classic BIR with / without relevance | `BIRWithRelevance` / `BIRWithoutRelevance` |
| Extended BIR with / without relevance | `ExtendedBIRWithRelevance` / `ExtendedBIRWithoutRelevance` |
| VSM cosine | `VSM` |
| LSI cosine, k = 100 | `LSI` |
| BM25, k1 = 1.2, b = 0.75 | `BM25` |
| MLE language model | `MLE` |
| Jelinek–Mercer, lambda = 0.2 | `JelinekMercer` |

Models are cached and relevance-aware variants receive the selected query ID. Streamlit caching
also reuses the MEDLINE index and document rankings within a session.

## Implemented evaluation measures

The functions in `metriques.py` implement:

- `precision_at_k(retrieved, relevant, k)`
- `recall_at_k(retrieved, relevant, k)`
- `f1_at_k(retrieved, relevant, k)`
- `average_precision(retrieved, relevant)`
- `mean_average_precision(rankings, relevant_by_query)`
- `courbe_precision_rappel(retrieved, relevant)`

Precision and recall are calculated from the top `k` returned document IDs. In the global
comparison, mean values are computed over the 30 MEDLINE queries.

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

res = pickle.load(open("result/results_ExtendedBIR.pkl", "rb"))
res["ExtendedBIR_sans_pertinence"][1][:10]   # top 10 of query 1, Extended BIR without relevance
res["ExtendedBIR_avec_pertinence"][1][:10]   # top 10 of query 1, Extended BIR with relevance

res = pickle.load(open("results/results_BM25.pkl", "rb"))
res["BM25"][1][:10]                     # top 10 documents of query 1 with BM25

res = pickle.load(open("results/results_MLE.pkl", "rb"))
res["LM_MLE"][1][:10]                   # top 10 documents of query 1 with MLE
```

## Design choices and caveats

- **BIR with relevance data** uses all the judgments of `MED.REL` for the evaluated query, as
  required by the lab. The model therefore "sees" the judgments that are also used for the
  evaluation, so its scores are **optimistic** and must be interpreted with this in mind.
- **BIR without relevance data** gives the same score to all documents that contain the same
  query terms, hence many ties.
- A term occurring in more than half of the documents gets a **negative** weight in the BIR
  formulas; this is the expected behavior of the course formulas.
- **Extended BIR**: the course does not define the document weight `w_ij` and the query weight
  `qtf_i` of the extended formula, so the definitions of the lab script are used: `w_ij` is the
  TF-IDF weight already stored in `index.pkl` and `qtf_i` is binary. The sum runs over the
  **distinct** terms of the query; a term absent from the document has `w_ij = 0` and does not
  contribute. Thanks to the +0.5 smoothing, no division by zero can occur. The variant with
  relevance data is **optimistic** for the same reason as the classic BIR with relevance data.
  Because the weights can be negative, a document containing only very frequent query terms can
  be ranked below documents that contain no query term (score 0).
- **BM25**: the document length `dl` is the number of indexed terms of the document (after stop-word
  removal and stemming), i.e. the sum of its row in `tf_raw`; `avdl` is the mean of `dl`. The sum runs
  over the **distinct** terms of the query. As with the BIR, the probabilistic IDF is negative for a
  term occurring in more than half of the documents (formula of the course, left unchanged).
- **MLE**: because the model has no smoothing, repeated absent query terms or out-of-vocabulary
  terms can exclude documents or every document from the ranking. This is inherent to maximum
  likelihood estimation without a smoothing rule.
- **Jelinek–Mercer**: out-of-vocabulary query terms are skipped, while in-vocabulary terms receive
  an interpolated document/collection probability. The configured lambda is intentionally fixed at
  0.2 in both the implementation and the UI.
- Only the judgments of the evaluated query are used for evaluation (P@10) and, for the
  *BIR / Extended BIR with relevance data*, for the weights: there is no information leak between
  queries.
- The base of the logarithm in the IDF only rescales the weights; it does not change the
  cosine-based rankings.
- The slide of the LSI exercise contains small numerical inconsistencies (σ₁ = 4.0989 and the
  sign of one coefficient of `D`); the code reproduces the correct values and the same ranking.

## Roadmap

- [x] Preprocessing and indexing
- [x] Vector Space Model, LSI (k = 100)
- [x] Classic BIR with / without relevance data
- [x] Extended BIR with / without relevance data _(`w_ij` = TF-IDF and binary `qtf_i`, as in the
      lab script, since the course does not define them)_
- [x] BM25 (k₁ = 1.2, b = 0.75)
- Language models:
  - [x]  MLE
  - [ ]  Laplace
  - [x]  Jelinek–Mercer (λ = 0.2)
  - [x]   Dirichlet
- Evaluation:
  - [x] P
  - [x] R
  - [x] F1
  - [x] precision–recall curve
  - [ ] interpolated precision–recall  curve
  - [x] MAP
  - [ ] interpolated MAP
  - [x] P@k (5,10)
  - [ ] R-Precision
  - [ ] RR
  - [ ] DCG@20
  - [ ] nDCG@20
  - [ ] Gain (%) on queries 1–10
- [ ] User interface (Streamlit)
- [ ] Final report (10–20 pages)
- [ ] _(Bonus)_ Learning to Rank

## References

- MEDLINE test collection: <http://ir.dcs.gla.ac.uk/resources/test_collections/medl/>
- Course notes: Chapter 4 (Boolean and vector models), Chapter 5 (LSI), Chapter 6 (probabilistic models).
