"""Text preprocessing consistent with the original notebook."""
import re
from functools import lru_cache

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
except ImportError as exc:  # pragma: no cover
    raise ImportError("Install nltk to use text preprocessing") from exc

@lru_cache(maxsize=1)
def get_stop_words():
    try:
        return set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return set(stopwords.words("english"))

@lru_cache(maxsize=1)
def ensure_tokenizer_resources():
    for resource, package in [("tokenizers/punkt", "punkt"), ("tokenizers/punkt_tab", "punkt_tab")]:
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(package, quiet=True)
    return True

def clean_review(text):
    """Return cleaned tokens using the notebook's cleaning rules."""
    ensure_tokenizer_resources()
    text = "" if text is None else str(text)
    text = re.sub(re.compile(r'<.*?>'), '', text)
    text = re.sub(re.compile(r'[^a-zA-z0-9\s]'), '', text)
    text = re.sub(re.compile(r'\d+'), '', text)
    text = text.lower()
    tokens = word_tokenize(text)
    stops = get_stop_words()
    return [word for word in tokens if word not in stops]

def clean_reviews(text):
    """Alias retained for notebook naming compatibility."""
    return clean_review(text)
