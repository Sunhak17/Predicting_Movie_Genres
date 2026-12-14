import re
import unicodedata
from typing import Any
from urllib.parse import unquote

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

CUSTOM_STOPWORDS = {"film", "movie", "story", "plot", "later", "tells", "goes", "gets", "takes", "finds"}
STOPWORDS = ENGLISH_STOP_WORDS | CUSTOM_STOPWORDS

def clean_plot(text: Any) -> str:
    text = str(text)
    text = re.sub(r"\[\d+\]", " ", text)  # citation markers like [1]
    text = re.sub(r"\[citation needed\]", " ", text, flags=re.I)
    text = re.sub(r"http\S+", " ", text)  # URLs
    text = re.sub(r"\s+", " ", text)  # line breaks, tabs, repeated spaces
    return text.strip()

def preprocess(text: str) -> str:
    text = text.lower()
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 2]
    return " ".join(tokens)

# 18 target genres (TMDB list without "TV Movie"). Each raw genre phrase ("crime thriller film", ...)
# is matched against these rules in order: the first match decides the genre of that phrase.
GENRE_RULES: list[tuple[str, str]] = [
    ("documentary", r"documentar|docudrama|docufiction|mockumentary"),
    ("animation", r"animat|anime|cartoon|stop.motion"),
    ("western", r"western"),
    ("war", r"\bwar\b|military|world war|propaganda|partisan"),
    ("science fiction", r"science.fiction|sci.?fi|speculative|cyberpunk|dystopi|apocalyp|space opera|alien|time travel"
                        r"|tokusatsu|kaiju"),
    ("horror", r"horror|slash?her|zombie|vampire|monster|splatter|werewolf|ghost|giallo|found footage"),
    ("fantasy", r"fantasy|supernatural|fairy|sword and sorcery|mytholog|folklore"),
    ("music", r"music|dance|soundtrack|concert|rumbera"),
    ("action", r"action|martial arts|kung fu|wuxia|superhero|disaster|heroic bloodshed|masala|blaxploitation"),
    ("crime", r"crime|noir|gangster|heist|police|mafia|yakuza|legal|courtroom|\btrial\b|prison|\bhood film"),
    ("mystery", r"mystery|detective|whodunit"),
    ("thriller", r"thriller|suspense|psychological|erotic|\bspy\b|espionage|revenge"),
    ("romance", r"romance|romantic|\blove\b|rom.?com"),
    ("adventure", r"adventure|swashbuckl|jungle|survival|treasure|pirate|road movie"),
    ("comedy", r"comed|dramedy|parody|satir|slapstick|farce|spoof|humou?r|buddy|beach party"),
    ("family", r"family|children|\bkids?\b|teen|christmas"),
    ("history", r"histor|biograph|bio.?pic|period|epic|jidaigeki|sword.and.sandal"),
    ("drama", r"drama|social|sports?\b|boxing|football|coming.of.age|political|religious|devotional"),
]
_GENRE_PATTERNS = [(name, re.compile(pat)) for name, pat in GENRE_RULES]

# several genres listed: the most specific one is the main label (drama and comedy only win when nothing else is listed)
GENRE_PRIORITY: list[str] = ["documentary", "animation", "western", "war", "science fiction", "horror", "fantasy",
                             "music", "mystery", "crime", "thriller", "action", "adventure", "romance", "family",
                             "history", "comedy", "drama"]
GENRE_CLASSES: list[str] = sorted(GENRE_PRIORITY)

def genre_list(raw: Any) -> list[str]:
    # all target genres in a raw genre string, in order: 'drama film, war film' -> ['drama', 'war']
    found: list[str] = []
    for phrase in re.split(r"[,/|;]| and ", str(raw).lower()):
        phrase = phrase.strip()
        if not phrase or phrase == "unknown":
            continue
        name = next((n for n, p in _GENRE_PATTERNS if p.search(phrase)), None)
        if name and name not in found:
            found.append(name)
    return found

def main_genre(raw: Any) -> str:
    # main label: the most specific listed genre, or 'unknown'
    found = genre_list(raw)
    return min(found, key=GENRE_PRIORITY.index) if found else "unknown"

# 8 film industries + "Other". Raw origins are wiki labels (American, Tamil, ...) or country names
# (French, Netherlands, ...), so both forms are listed.
ORIGIN_GROUPS: dict[str, set[str]] = {
    "Hollywood": {"American"},
    "Bollywood": {"Bollywood", "Indian", "Tamil", "Telugu", "Malayalam", "Kannada", "Marathi", "Bengali",
                  "Punjabi", "Assamese", "Gujarati"},
    "Korean": {"South_Korean", "Korean"},
    "Japanese": {"Japanese"},
    "Chinese": {"Chinese"},
    "Hong Kong": {"Hong Kong"},
    "Khmer": {"Cambodian", "Cambodia", "Khmer"},
    "European": {"British", "French", "Italian", "Spanish", "German", "Russian", "Swedish", "Belgian", "Norwegian",
                 "Polish", "Irish", "Danish", "Dutch", "Finnish", "Greek", "Portuguese", "Czech", "Hungarian",
                 "Austrian", "Swiss", "Romanian", "Yugoslav", "Serbian", "Croatian", "Ukrainian", "Bulgarian",
                 "Icelandic", "Slovak", "Slovenian", "Estonian", "Latvian", "Lithuanian", "Bosnian", "Albanian",
                 "Netherlands", "Denmark", "Finland", "Greece", "Portugal", "Czech Republic", "Czechoslovakia",
                 "Hungary", "Austria", "Switzerland", "Romania", "Yugoslavia", "Serbia", "Croatia", "Ukraine",
                 "Bulgaria", "Iceland", "Slovakia", "Slovenia", "Estonia", "Latvia", "Lithuania", "Luxembourg",
                 "East Germany", "Kingdom of the Netherlands"},
}
ORIGIN_CLASSES: list[str] = [*ORIGIN_GROUPS, "Other"]
_ORIGIN_LOOKUP = {name: group for group, names in ORIGIN_GROUPS.items() for name in names}

def origin_group(origin: Any) -> str:
    # raw origin ('Tamil', 'French', 'Cambodian', ...) -> one of ORIGIN_CLASSES
    return _ORIGIN_LOOKUP.get(str(origin).strip(), "Other")

# ---- duplicate + outlier helpers (notebooks 01_data_exploration and 02_data_cleaning)

def normalize_wiki_url(url: Any) -> str:
    # same article written differently ('%27' vs "'", http vs https, mobile site) -> one key
    if not isinstance(url, str) or not url.strip():
        return ""
    u = unquote(url.strip()).lower()
    u = re.sub(r"^https?://(?:en\.m\.|en\.)?wikipedia\.org/wiki/", "", u)
    return u.replace(" ", "_")

def title_year_key(title: pd.Series, year: pd.Series) -> pd.Series:
    # '2001: A Space Odyssey', 1968 -> '2001aspaceodyssey|1968'
    return title.astype(str).str.lower().str.replace(r"[^a-z0-9]", "", regex=True) + "|" + year.astype(str)

def plot_start(plot: pd.Series, n: int = 200) -> pd.Series:
    # first n characters, case and punctuation ignored: catches near-identical copies
    return plot.astype(str).str.lower().str.replace(r"\W+", " ", regex=True).str.strip().str[:n]

def iqr_fences(values: pd.Series, k: float = 1.5) -> tuple[float, float]:
    # Tukey's fences: outside [Q1 - k*IQR, Q3 + k*IQR] is an outlier (k=3: extreme only)
    q1, q3 = values.quantile([0.25, 0.75])
    return float(q1 - k * (q3 - q1)), float(q3 + k * (q3 - q1))

def frequent_classes(values: pd.Series, min_count: int) -> list[Any]:
    counts = values.value_counts()
    return counts.loc[counts >= min_count].index.tolist()

def group_rare(values: pd.Series, keep: list[Any], other: str = "Other") -> pd.Series:
    return values.where(values.isin(keep), other)

def text_or_none(v: Any) -> str | None:
    return v if isinstance(v, str) and v.strip() and v.lower() != "unknown" else None
