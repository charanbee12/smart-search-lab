# Smart Search Lab

An interactive information retrieval app built with Python, Streamlit, NLTK and scikit-learn.

## Features

| Tab | Technique | Example input |
|---|---|---|
| Ranked search | TF-IDF weighting and cosine similarity, with stop-word removal and Porter stemming | `cloud data storage` |
| Phrase search | Positional index to find words in exact order | `cloud storage` |
| Wildcard (k-gram) | Bigram filtering followed by pattern matching | `stor*` |
| Spell check | Closest vocabulary words by Levenshtein edit distance | `serch` |
| Soundex | Matches words that sound alike | `stoarage` |

You can edit the documents in the sidebar, one document per line.

## Installation

```bash
python -m pip install -r requirements.txt
```

If you see `No module named pip`, run `python -m ensurepip --upgrade` first.

## Run

```bash
python -m streamlit run search_lab.py
```

Open http://localhost:8501 in your browser. Press `Ctrl+C` in the terminal to stop the app.

## How it works

1. **Ranked search:** documents and the query become TF-IDF vectors. Documents are sorted by cosine similarity.
2. **Phrase search:** the index stores each word's positions. A phrase matches when its words appear at consecutive positions.
3. **Wildcard search:** words containing the pattern's bigrams become candidates. A pattern check then removes false matches.
4. **Spell check:** the five vocabulary words with the smallest edit distance are suggested.
5. **Soundex:** each word is reduced to a letter and three digits. Words with the same code are listed.

## Project structure

| File | Description |
|---|---|
| `search_lab.py` | Application and algorithms |
| `requirements.txt` | Dependencies |
| `README.md` | Documentation |

## Limitations

- Only English letters (a to z) are indexed; numbers are ignored.
- Phrase, wildcard, spelling and Soundex searches use words without stemming.
- Suggestions and matches come only from words in the entered documents.

## Academic project

Subject: Information Retrieval Systems
basic  assignment for the implementation of the information retrival systems .
hello babyy 

