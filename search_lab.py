"""Smart Search Lab - run: streamlit run search_lab.py"""
import re
from collections import defaultdict

import streamlit as st
from nltk.metrics.distance import edit_distance
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

stemmer = PorterStemmer()

SAMPLE = """Cloud computing provides scalable storage for large data.
Machine learning uses data to improve search results.
Search engines rank documents using term weights.
Students stored their data in cloud storage.
Digital libraries help students search research documents."""


def words(text):
    return re.findall(r"[a-z]+", text.lower())


def terms(text):
    return [stemmer.stem(w) for w in words(text) if w not in ENGLISH_STOP_WORDS]


def ranked_search(query, docs):
    """(document number, cosine score) pairs, best first."""
    vectorizer = TfidfVectorizer(analyzer=terms)
    try:
        matrix = vectorizer.fit_transform(docs)
    except ValueError:  # no indexable words
        return []
    scores = cosine_similarity(vectorizer.transform([query]), matrix)[0]
    return sorted(((i, float(s)) for i, s in enumerate(scores) if s > 0), key=lambda x: -x[1])


def positional_index(docs):
    index = defaultdict(lambda: defaultdict(list))
    for doc, text in enumerate(docs):
        for position, word in enumerate(words(text)):
            index[word][doc].append(position)
    return index


def phrase_search(phrase, docs):
    query, index = words(phrase), positional_index(docs)
    if not query:
        return []
    return [doc for doc in range(len(docs))
            if any(all(start + k in index.get(w, {}).get(doc, []) for k, w in enumerate(query))
                   for start in index.get(query[0], {}).get(doc, []))]


def bigrams(text):
    return {text[i:i + 2] for i in range(len(text) - 1)}


def wildcard_search(pattern, vocabulary):
    pattern = pattern.lower().strip()
    needed = set().union(*(bigrams(part) for part in f"${pattern}$".split("*")))
    regex = re.compile(".*".join(map(re.escape, pattern.split("*"))))
    candidates = [w for w in vocabulary if needed <= bigrams(f"${w}$")]
    return candidates, [w for w in candidates if regex.fullmatch(w)]


def suggest(word, vocabulary, limit=5):
    return sorted((edit_distance(word.lower(), w), w) for w in vocabulary)[:limit]


def soundex(word):
    word = "".join(words(word)).upper()
    if not word:
        return ""
    groups = ("BFPV", "CGJKQSXZ", "DT", "L", "MN", "R")
    codes = {c: str(n) for n, group in enumerate(groups, 1) for c in group}
    result, previous = word[0], codes.get(word[0], "")
    for char in word[1:]:
        code = codes.get(char, "")
        if code and code != previous:
            result += code
        if char not in "HW":  # H and W do not separate equal codes
            previous = code
    return (result + "000")[:4]


def main():
    st.set_page_config(page_title="Smart Search Lab", page_icon="🔎", layout="wide")
    st.title("🔎 Smart Search Lab")
    st.caption("Ranked retrieval, phrase search, wildcards, spelling correction and sound matching")

    raw = st.sidebar.text_area("Documents (one per line)", SAMPLE, height=300)
    docs = [line.strip() for line in raw.splitlines() if line.strip()]
    if not docs:
        st.warning("Add at least one document in the sidebar.")
        return
    vocabulary = sorted({w for d in docs for w in words(d)})
    st.sidebar.metric("Documents", len(docs))
    st.sidebar.metric("Unique words", len(vocabulary))

    ranked, phrase, wild, spell, sound = st.tabs(
        ["Ranked search", "Phrase search", "Wildcard (k-gram)", "Spell check", "Soundex"])

    with ranked:
        query = st.text_input("Search query", "cloud data storage")
        hits = ranked_search(query, docs)
        if not hits:
            st.info("No matching documents.")
        for doc, score in hits:
            st.markdown(f"**D{doc + 1}** · score {score:.3f}")
            st.progress(min(score, 1.0))
            st.write(docs[doc])

    with phrase:
        query = st.text_input("Exact phrase", "cloud storage")
        hits = phrase_search(query, docs)
        st.write(f"{len(hits)} document(s) matched")
        for doc in hits:
            st.success(f"D{doc + 1}: {docs[doc]}")

    with wild:
        pattern = st.text_input("Pattern (use *)", "stor*")
        candidates, matches = wildcard_search(pattern, vocabulary)
        st.write("Candidates from bigram filter:", ", ".join(candidates) or "none")
        st.write("Final matches:", ", ".join(matches) or "none")

    with spell:
        word = st.text_input("Misspelled word", "serch")
        st.table([{"Suggestion": w, "Edit distance": d} for d, w in suggest(word, vocabulary)])

    with sound:
        word = st.text_input("Word or name", "stoarage")
        code = soundex(word)
        st.metric("Soundex code", code or "-")
        st.write("Similar sounding words:",
                 ", ".join(w for w in vocabulary if code and soundex(w) == code) or "none")


if __name__ == "__main__":
    main()
