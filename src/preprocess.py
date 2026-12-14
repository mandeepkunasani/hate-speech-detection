"""Tweet cleaning shared by training and prediction."""
import html
import re

URL = re.compile(r"https?://\S+|www\.\S+")
MENTION = re.compile(r"@\w+")
RETWEET = re.compile(r"\brt\b")
NON_LETTERS = re.compile(r"[^a-z#\s']")
SPACES = re.compile(r"\s+")


def clean_tweet(text: str) -> str:
    """Lower-case a tweet and strip URLs, @mentions, 'RT' markers and symbols.

    Stopwords are kept on purpose: short words such as "you", "go" and "back"
    often decide whether a tweet is abusive, and TF-IDF already down-weights them.
    """
    text = html.unescape(str(text)).lower()
    text = URL.sub(" ", text)
    text = MENTION.sub(" ", text)
    text = RETWEET.sub(" ", text)
    text = NON_LETTERS.sub(" ", text)
    return SPACES.sub(" ", text).strip()
