# predictor.py
import nltk
from collections import defaultdict, Counter
from nltk.util import ngrams
import string

class PredictiveModel:
    def __init__(self, corpus=None):
        self.unigrams = Counter()
        self.bigrams = Counter()
        self.trigrams = Counter()
        self.word_list = set()
        if corpus:
            self.train(corpus)
        else:
            self._load_default_corpus()

    def _load_default_corpus(self):
        from nltk.corpus import brown
        words = [w.lower() for w in brown.words() if w.isalpha()]
        self.train(words)

    def train(self, words):
        words = [w.lower().strip() for w in words if w.isalpha()]
        self.word_list.update(words)

        # Unigrams
        self.unigrams.update(words)

        # Bigrams
        bg = list(ngrams(words, 2))
        self.bigrams.update(bg)

        # Trigrams
        tg = list(ngrams(words, 3))
        self.trigrams.update(tg)

    def predict_next(self, context, prefix="", top_k=5):
        """
        context: list of previous words (e.g., ['how', 'are'])
        prefix: partial current word (e.g., 'y')
        Returns: list of top_k word suggestions
        """
        candidates = []

        # If prefix is given, get words starting with prefix
        if prefix:
            candidates = [w for w in self.word_list if w.startswith(prefix)]
        else:
            candidates = list(self.unigrams.keys())

        # Score candidates using n-gram context
        scores = {}
        for word in candidates:
            score = 0
            # Trigram: P(word | w_{-2}, w_{-1})
            if len(context) >= 2:
                trigram = (context[-2], context[-1], word)
                score += self.trigrams[trigram] * 3
            # Bigram: P(word | w_{-1})
            if len(context) >= 1:
                bigram = (context[-1], word)
                score += self.bigrams[bigram] * 2
            # Unigram (fallback)
            score += self.unigrams[word] * 1
            scores[word] = score

        # Sort and return top_k
        sorted_words = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [word for word, _ in sorted_words[:top_k]]