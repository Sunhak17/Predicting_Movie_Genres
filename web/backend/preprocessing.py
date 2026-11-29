"""Text preprocessing. MUST stay identical to `preprocess()` in notebooks/04_nlp_features.ipynb,
otherwise the model sees text in a different form than it was trained on."""
import re
import unicodedata

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

CUSTOM_STOPWORDS = {"film", "movie", "story", "plot", "later", "tells", "goes", "gets", "takes", "finds"}
STOPWORDS = ENGLISH_STOP_WORDS | CUSTOM_STOPWORDS


def preprocess(text: str) -> str:
    text = text.lower()
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 2]
    return " ".join(tokens)
