# VSM — Trump Speeches

A Vector Space Model (VSM) information retrieval system built over 56 Trump speeches (June 2015 – November 2016).

## How it works

- Preprocessing: lowercasing, punctuation removal, stopword filtering
- Indexing: inverted index with raw term frequency (tf)
- Weighting: `tf * idf` where `idf = log(N / df)`
- Retrieval: cosine similarity between query and document vectors, filtered by threshold `alpha`
- Index is saved/loaded as `vsm_index.json`

## Requirements

```
pip install nltk pyqt5
```

WordNet must be downloaded once:
```python
import nltk
nltk.download('wordnet')
nltk.download('omw-1.4')
```

## Usage

**CLI**
```
python main.py
```

| Option | Description |
|--------|-------------|
| 1 | Build / rebuild index |
| 2 | Load saved index |
| 3 | Run gold standard queries |
| 4 | Free text query search |
| 5 | Index statistics |
| 6 | Change alpha threshold |
| 7 | Exit |

**GUI**
```
python gui.py
```
Requires the index to be built first via `main.py` option 1.

## Files

| File | Description |
|------|-------------|
| `main.py` | CLI — indexing and retrieval logic |
| `gui.py` | PyQt5 GUI frontend |
| `vsm_index.json` | Saved index (generated on first build) |
| `Stopword-List.txt` | Stopwords used during preprocessing |
| `Trump Speechs/` | 56 speech documents |
