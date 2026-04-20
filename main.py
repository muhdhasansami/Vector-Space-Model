# MAIN.PY - MAIN PROGRAM + LOGIC.
# GUI.PY - GRAPHIC INTERFACE. IMPORTS LOGIC FROM MAIN.PY.

# Run "python main.py" to run the CLI version.
# Run "python gui.py" to run the GUI version.

import os                                   # for filing purposes
import re                                   # for tokenisation
import math                                 # for vector math / log
import json                                 # for indexing
from nltk.stem import WordNetLemmatizer     # lemmatizer

# Global lemmatizer instance 
lemmatizer = WordNetLemmatizer()

# similarity threshold for filtering results
# can be changed at runtime, I found 0.0002 as the sweet spot.
ALPHA = 0.0002  

# ======= GOLD STANDARD QUERIES =======
GOLD_STANDARD = [
    "massive inflow of refugees",
    "pakistan afghanistan",
    "Hillary Clinton",
    "personnel policies",
    "united plane",
    "develop solutions",
    "developments praised",
    "muslims",
    "American Energy Revolution",
    "Future of new America",
    "Hillary clinton is the worst looser",
    "no patience for injustice",
    "Global interests",
    "pakistan afghanistan aid",
    "biggest plane wanted hour",
    "near architect box",
    "peaceful change"
]

# ======= LOAD STOPWORDS ========
# This function loads stopwords from file stopwords.txt.
def load_stopwords(filepath):
    stopwords = set()
    if not os.path.exists(filepath):
        return stopwords
    f = open(filepath, 'r')
    for line in f:
        word = line.strip().lower()
        if word:
            stopwords.add(word)
    f.close()
    return stopwords

# ======= TOKENIZE =======
# Tokenizes text: lowercase, remove punctuation, splits on whitespace,
# removes stopwords, and applies lemmatization.
def tokenize(text, stopwords):
    
    result = []
    
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    for token in tokens:
        if token not in stopwords and len(token) > 1:
            result.append(lemmatize(token))
    return result

# ======= NLTK LEMMATIZER =======
# Lemmatizes a word using NLTK WordNetLemmatizer.
# Tries noun form first, then verb form to get the best base form.
def lemmatize(word):
    noun_form = lemmatizer.lemmatize(word, pos='n')
    if noun_form != word:
        return noun_form
    return lemmatizer.lemmatize(word, pos='v')

# ======= LOAD DOCUMENTS =======
# Loads all speeches' .txt files from the given directory.
# Uses the numeric part of the filename as the doc ID (e.g. speech_12.txt -> 12).
def load_documents(directory):
    docs = {}
    files = sorted(os.listdir(directory))
    for fname in files:
            fpath = os.path.join(directory, fname)
            f = open(fpath, 'r', encoding='utf-8', errors='ignore')
            content = f.read()
            f.close()
            doc_id = int(re.sub(r"[^0-9]", "", fname))
            docs[doc_id] = content
    return docs

# ======= BUILD TF INDEX =======
# Computes raw term frequency for a list of tokens.
# Returns count of each term
def compute_tf(tokens):
    tf = {}
    for token in tokens:
        if token in tf:
            tf[token] += 1
        else:
            tf[token] = 1
    return tf

# ======= BUILD INVERTED INDEX =======
# Builds an inverted index with tf values and filters by min_tf and min_df.
# min_tf: minimum term frequency in a doc to include.
# min_df: minimum document frequency to include term in vocabulary.
# Returns: (inverted_index, doc_tf_map, vocab)
#   inverted_index: {term: {doc_id: tf}}
#   doc_tf_map:     {doc_id: {term: tf}}
#   vocab:          set of all accepted terms

def build_inverted_index(docs, stopwords, min_tf=1, min_df=1):
    inverted_index = {}
    doc_tf_map = {}

    print("\n[ Building index from documents... ]")
    for doc_id, text in docs.items():
        tokens = tokenize(text, stopwords)
        tf = compute_tf(tokens)
        doc_tf_map[doc_id] = {}
        
        for term, count in tf.items():
            if count >= min_tf:
                doc_tf_map[doc_id][term] = count
                
                if term not in inverted_index:
                    inverted_index[term] = {}
                inverted_index[term][doc_id] = count

    # Filter by min_df
    terms_to_remove = []
    for term, postings in inverted_index.items():
        if len(postings) < min_df:
            terms_to_remove.append(term)
    for term in terms_to_remove:
        del inverted_index[term]
        for doc_id in doc_tf_map:
            if term in doc_tf_map[doc_id]:
                del doc_tf_map[doc_id][term]

    vocab = set(inverted_index.keys())
    print("Index built. Vocabulary size: " + str(len(vocab)))
    return inverted_index, doc_tf_map, vocab

# ======= COMPUTE IDF =======
# Computes IDF for each term using formula: idf(t) = log(N / df(t))
# Returns: {term: idf_value}
def compute_idf(inverted_index, num_docs):
    idf = {}
    for term, postings in inverted_index.items():
        df = len(postings)
        currentIdf = math.log(float(num_docs)/ float(df))
        idf[term] = currentIdf
    return idf

# ======= COMPUTE TF-IDF DOCUMENT VECTORS =======
# Computes tf-idf weighted vectors for each document.
def compute_doc_vectors(doc_tf_map, idf):
    doc_vectors = {}
    for doc_id, tf in doc_tf_map.items():
        vec = {}
        for term, count in tf.items():
            if term in idf:
                vec[term] = float(count) * idf[term]
        doc_vectors[doc_id] = vec
    return doc_vectors

# ======= COMPUTE VECTOR MAGNITUDE =======
# Computes the magnitude of a vector.
def vector_magnitude(vec):
    total = 0.0
    for val in vec.values():
        total += val * val
    
    return math.sqrt(total)

# ======= COSINE SIMILARITY =======
# Computes cosine similarity between a query vector and a document vector.
# Uses dot product divided by the product of their magnitudes.
def cosine_similarity(query_vec, doc_vec, doc_magnitude):
    dot = 0.0
    for term, qval in query_vec.items():
        if term in doc_vec:
            dot += qval * doc_vec[term]
    if dot == 0.0:
        return 0.0
    q_mag = vector_magnitude(query_vec)
    if q_mag == 0.0 or doc_magnitude == 0.0:
        return 0.0
    return dot / (q_mag * doc_magnitude)

# ======= PROCESS QUERY =======
# Processes a free-text query: tokenizes, builds tf-idf vector,
# computes cosine similarity with all documents, filters by alpha,
# and returns a ranked list of (doc_id, score).
def process_query(query_text, stopwords, idf, doc_vectors, doc_magnitudes, alpha=ALPHA):
    
    tokens = tokenize(query_text, stopwords)
    if not tokens:
        return []

    # Build query tf vector
    query_tf = compute_tf(tokens)

    # Build query tfidf vector (only terms in vocabulary)
    query_vec = {}
    for term, count in query_tf.items():
        if term in idf:
            query_vec[term] = float(count) * idf[term]

    if not query_vec:
        return []

    # Score all documents
    scores = []
    for doc_id, doc_vec in doc_vectors.items():
        score = cosine_similarity(query_vec, doc_vec, doc_magnitudes[doc_id])
        if score >= alpha:      # only include scores greater than alpha
            scores.append((doc_id, score))

    # Sort by descending scores
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores

# ======= SAVE INDEX =======
# Serializes and saves the index data to disk as a JSON.
def save_index(data, filepath):
    f = open(filepath, 'w', encoding='utf-8')
    json.dump(data, f)
    f.close()
    print("[*] Index saved to: " + filepath)

# ======= LOAD INDEX =======
# Loads and deserializes index data from a JSON file.
# JSON converts all keys to strings, so doc_id keys are cast back to integers.
def load_index(filepath):
    f = open(filepath, 'r', encoding='utf-8')
    data = json.load(f)
    f.close()

    # Extract docIDs as numbers
    data["doc_vectors"] = {int(k): v for k, v in data["doc_vectors"].items()}
    data["doc_magnitudes"] = {int(k): v for k, v in data["doc_magnitudes"].items()}
    for term in data["inverted_index"]:
        data["inverted_index"][term] = {int(k): v for k, v in data["inverted_index"][term].items()}

    print("Index loaded from: " + filepath)
    return data

# ======= DISPLAY RESULTS =======
# Outputs the results on the CLI
def display_results(query_text, results):
    # results is already sorted by descending score from process_query
    doc_ids = [doc_id for doc_id, score in results]
    print("Query: " + query_text)
    print("Length=" + str(len(doc_ids)))
    print(str(doc_ids) + "\n")

# ======= BUILD INDEX MENU =======
# Builds the index with default min_tf=1 and min_df=1.
def menu_build_index(stopwords):
    print("\n--- Build / Rebuild Index ---")
    docs = load_documents("Trump Speechs")
    num_docs = len(docs)
    print("Loaded " + str(num_docs) + " documents.")

    inverted_index, doc_tf_map, vocab = build_inverted_index(docs, stopwords)
    idf = compute_idf(inverted_index, num_docs)
    doc_vectors = compute_doc_vectors(doc_tf_map, idf)

    doc_magnitudes = {}
    for doc_id, vec in doc_vectors.items():
        doc_magnitudes[doc_id] = vector_magnitude(vec)

    index_data = {
        "inverted_index": inverted_index,
        "idf": idf,
        "doc_vectors": doc_vectors,
        "doc_magnitudes": doc_magnitudes,
        "num_docs": num_docs,
        "vocab_size": len(vocab)
    }

    save_index(index_data, "vsm_index.json")
    print("Index ready. Vocabulary: " + str(len(vocab)) + " terms, Documents: " + str(num_docs))
    return index_data

# ======= LOAD INDEX MENU =======
# Loads an existing index from disk if available.
def menu_load_index():
    if not os.path.exists("vsm_index.json"):
        print("[ERROR] No saved index found. Please build the index first.")
        return None
    return load_index("vsm_index.json")

# ======= RUN GOLD STANDARD =======
# Runs all 17 gold standard queries and displays results for each.
def run_gold_standard(index_data, stopwords):
    idf = index_data["idf"]
    doc_vectors = index_data["doc_vectors"]
    doc_magnitudes = index_data["doc_magnitudes"]

    print("\n--- Running 17 Gold Standard Queries ---")
    for i, query in enumerate(GOLD_STANDARD):
        results = process_query(query, stopwords, idf, doc_vectors, doc_magnitudes)
        display_results(query, results)

# ======= FREE TEXT QUERY =======
# Accepts a free-text query from the user and displays matching documents.
def run_free_query(index_data, stopwords):
    idf = index_data["idf"]
    doc_vectors = index_data["doc_vectors"]
    doc_magnitudes = index_data["doc_magnitudes"]

    print("\n===== Free Text Query Search =====\n")
    query = input("Enter your query: ").strip()
    if not query:
        print("  Empty query.")
        return

    # process query and get doc_ids
    results = process_query(query, stopwords, idf, doc_vectors, doc_magnitudes)
    doc_ids = [doc_id for doc_id, score in results]
    
    print("Query: " + query)
    print("Length=" + str(len(doc_ids)))
    print(str(doc_ids))

    # also print top 10 documents by descending score
    print("\nTOP 10 DOCUMENTS WITH SCORE:")
    for i, (doc_id, score) in enumerate(results[:10]):
        print(str(i + 1) + ". doc=" + str(doc_id) + "\t\tSCORE = " + str(round(score, 6)))

# ======= CHANGE ALPHA =======
# Allows the user to update the alpha similarity threshold at runtime.
def change_alpha():
    global ALPHA
    print("\n  Current alpha = " + str(ALPHA))
    try:
        val = float(input("  Enter new alpha value: ").strip())
        ALPHA = val
        print("  Alpha updated to: " + str(ALPHA))
    except ValueError:
        print("  Invalid value. Alpha unchanged.")

# ======= SHOW INDEX STATS =======
# Displays statistics about the loaded index including top terms by document frequency.
def menu_show_stats(index_data):
    print("\n--- Index Statistics ---")
    print("  Total documents  : " + str(index_data["num_docs"]))
    print("  Vocabulary size  : " + str(index_data["vocab_size"]))
    print("  Alpha threshold  : " + str(ALPHA))
    
# ======= MAIN FUNCTION =======
# Entry point. Provides a CLI menu for building/loading the index,
# running predefined queries, free-text search, and viewing stats.
def main():
    print("=" * 50)
    print("   Vector Space Model (VSM) - Trump Speeches")
    print("=" * 50)

    stopwords = load_stopwords("Stopword-List.txt")
    print("[*] Loaded " + str(len(stopwords)) + " stopwords.")

    index_data = None

    # load index if it exists
    if os.path.exists("vsm_index.json"):
        print("[*] Found existing index file.")
        index_data = menu_load_index()

    while 1:
        print("\n========== MAIN MENU ==========")
        print("  1. Build / Rebuild Index")
        print("  2. Load Saved Index")
        print("  3. Run Gold Standard Queries")
        print("  4. Free Text Query Search")
        print("  5. Show Index Statistics")
        print("  6. Change Alpha Threshold")
        print("  7. Exit")
        print("================================")
        choice = input("  Select option: ").strip()

        if choice == "1":
            index_data = menu_build_index(stopwords)

        elif choice == "2":
            index_data = menu_load_index()

        elif choice == "3":
            if index_data is None:
                print("  [!] Please build or load an index first.")
            else:
                run_gold_standard(index_data, stopwords)

        elif choice == "4":
            if index_data is None:
                print("  [!] Please build or load an index first.")
            else:
                run_free_query(index_data, stopwords)

        elif choice == "5":
            if index_data is None:
                print("  [!] Please build or load an index first.")
            else:
                menu_show_stats(index_data)

        elif choice == "6":
            change_alpha()

        elif choice == "7":
            print("\n  Goodbye.")
            break

        else:
            print("  [!] Invalid option. Please enter 1-6.")

if __name__ == "__main__":
    main()
