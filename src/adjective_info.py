import nltk
from nltk.corpus import wordnet as wn
from nltk.stem import WordNetLemmatizer

def check_adjective(w: str) -> bool:
    """
    Returns True if the word appears in WordNet with any adjective sense.
    Uses lemmatization so forms like 'bigger' -> 'big' are handled.
    """
    if not isinstance(w, str) or not w or not w.strip():
        return False

    token = w.lower().strip()

    # Ensure data is present (downloads once, then cached)
    try:
        wn.ensure_loaded()
    except LookupError:
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)

    lemma = WordNetLemmatizer().lemmatize(token, pos='a')

    # WordNet stores adjectives as 'a' and satellite adjectives as 's'
    return bool(wn.synsets(lemma, pos=wn.ADJ) or wn.synsets(lemma, pos=wn.ADJ_SAT))

# Example usage:
if __name__ == "__main__":
    print("dog:", check_adjective("dog"))    # expected: False
    print("blue:", check_adjective("blue"))  # expected: True
