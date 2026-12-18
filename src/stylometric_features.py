"""Fixed, document-local stylometric measurements; no corpus fitting or metadata."""

from collections import Counter
import re
import unicodedata

import numpy as np
import pandas as pd


# A small, predefined English list, not selected using this corpus or its labels.
FUNCTION_WORDS = (
    "a", "an", "the", "and", "or", "but", "if", "because", "as", "while",
    "of", "to", "in", "on", "at", "by", "for", "from", "with", "without",
    "about", "into", "over", "under", "between", "through", "is", "am", "are",
    "was", "were", "be", "been", "being", "have", "has", "had", "do", "does",
    "did", "can", "could", "will", "would", "shall", "should", "may", "might",
    "must", "not", "no", "it", "its", "this", "that", "these", "those", "i",
    "we", "you", "he", "she", "they", "my", "our", "your", "his", "her", "their",
)
PUNCTUATION = {
    "comma": ",", "period": ".", "semicolon": ";", "colon": ":",
    "question": "?", "exclamation": "!", "hyphen": "-", "dash": "–—",
    "apostrophe": "'’", "double_quote": '\"“”', "parenthesis": "()",
}
WORD_PATTERN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*", re.UNICODE)
SENTENCE_BOUNDARY = re.compile(r'''[.!?]+["'’”)\]]*(?:\s+|$)''')


def feature_descriptions():
    """One calculation/denominator for every output column, in fixed order."""
    descriptions = {
        "sentence_words_mean": "Mean word-token count across nonempty sentence segments.",
        "sentence_words_std": "Population standard deviation (ddof=0) of sentence word counts.",
        "word_chars_mean": "Mean Unicode letter count per word; internal apostrophes excluded.",
        "word_chars_std": "Population standard deviation of word letter counts.",
        "type_token_ratio": "Distinct casefolded word types / word tokens; length-sensitive.",
        "hapax_token_ratio": "Types occurring exactly once / word tokens; length-sensitive.",
        "short_word_ratio": "Words with at most 3 letters / word tokens.",
        "long_word_ratio": "Words with at least 7 letters / word tokens.",
        "contracted_word_ratio": "Tokens containing a straight/curly apostrophe / word tokens; includes possessives.",
        "uppercase_letter_ratio": "Uppercase Unicode letters / all Unicode letters.",
        "digit_char_ratio": "Unicode digit characters / all original text characters.",
        "whitespace_char_ratio": "Unicode whitespace characters / all original text characters.",
        "punctuation_char_ratio": "Unicode category P characters / all original text characters.",
    }
    for name, symbols in PUNCTUATION.items():
        descriptions[f"punct_{name}_ratio"] = (
            f"Occurrences of characters {symbols!r} / all original text characters."
        )
    for word in FUNCTION_WORDS:
        descriptions[f"function_{word}_ratio"] = (
            f"Exact casefolded token {word!r} count / all word tokens; contractions not expanded."
        )
    return pd.DataFrame(descriptions.items(), columns=["feature", "calculation"])


def extract_features(text):
    """Return finite features for one article, retaining the original text unchanged.

    Words are Unicode letter sequences, allowing internal straight/curly
    apostrophes. Hyphens split words; digits are not word tokens. Sentences
    split at runs of .!? followed by optional closing quotes/brackets and
    whitespace or end of text. Segments without words are ignored; a trailing
    segment without terminal punctuation is counted. This heuristic can split
    abbreviations and does not perform linguistic sentence parsing.
    Zero denominators produce zero, including for empty text.
    """
    if not isinstance(text, str):
        raise TypeError("Article text must be a string.")
    words = WORD_PATTERN.findall(text)
    counts = Counter(word.casefold().replace("’", "'") for word in words)
    lengths = np.array([sum(char.isalpha() for char in word) for word in words])
    sentence_lengths = [len(WORD_PATTERN.findall(segment))
                        for segment in SENTENCE_BOUNDARY.split(text)]
    sentence_lengths = [length for length in sentence_lengths if length]
    n_words, n_chars = len(words), len(text)
    n_letters = sum(char.isalpha() for char in text)

    def ratio(numerator, denominator):
        return float(numerator / denominator) if denominator else 0.0

    features = {
        "sentence_words_mean": float(np.mean(sentence_lengths)) if sentence_lengths else 0.0,
        "sentence_words_std": float(np.std(sentence_lengths)) if sentence_lengths else 0.0,
        "word_chars_mean": float(lengths.mean()) if n_words else 0.0,
        "word_chars_std": float(lengths.std()) if n_words else 0.0,
        "type_token_ratio": ratio(len(counts), n_words),
        "hapax_token_ratio": ratio(sum(n == 1 for n in counts.values()), n_words),
        "short_word_ratio": ratio(np.sum(lengths <= 3), n_words),
        "long_word_ratio": ratio(np.sum(lengths >= 7), n_words),
        "contracted_word_ratio": ratio(sum("'" in w or "’" in w for w in words), n_words),
        "uppercase_letter_ratio": ratio(sum(c.isalpha() and c.isupper() for c in text), n_letters),
        "digit_char_ratio": ratio(sum(c.isdigit() for c in text), n_chars),
        "whitespace_char_ratio": ratio(sum(c.isspace() for c in text), n_chars),
        "punctuation_char_ratio": ratio(sum(unicodedata.category(c).startswith("P") for c in text), n_chars),
    }
    for name, symbols in PUNCTUATION.items():
        features[f"punct_{name}_ratio"] = ratio(sum(text.count(c) for c in symbols), n_chars)
    for word in FUNCTION_WORDS:
        features[f"function_{word}_ratio"] = ratio(counts[word], n_words)
    return features
