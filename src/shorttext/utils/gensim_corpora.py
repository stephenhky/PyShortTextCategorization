
from collections import Counter
from typing import Optional

import gensim

from .textpreprocessing import tokenize


def generate_gensim_corpora(
        classdict: dict[str, list[str]],
        preprocess_and_tokenize: Optional[callable] = None
) -> tuple[gensim.corpora.Dictionary, list[list[tuple[int, int]]], list[str]]:
    """Generate gensim dictionary and corpus from training data.

    Args:
        classdict: Training data with class labels as keys and lists of texts as values.
        preprocess_and_tokenize: Function to preprocess and tokenize text. Default: tokenize.

    Returns:
        Tuple of (dictionary, corpus, class_labels).
    """
    if preprocess_and_tokenize is None:
        preprocess_and_tokenize = tokenize

    classlabels = sorted(classdict.keys())
    doc = [preprocess_and_tokenize(' '.join(classdict[classlabel])) for classlabel in classlabels]
    dictionary = gensim.corpora.Dictionary(doc)
    corpus = [dictionary.doc2bow(doctokens) for doctokens in doc]
    return dictionary, corpus, classlabels


def update_corpus_labels(
        dictionary: gensim.corpora.Dictionary,
        corpus: list[list[tuple[int, int]]],
        newclassdict: dict[str, list[str]],
        preprocess_and_tokenize: Optional[callable] = None
) -> tuple[list[list[tuple[int, int]]], list[list[tuple[int, int]]]]:
    """Update corpus with additional training data.

    Args:
        dictionary: Existing dictionary.
        corpus: Existing corpus.
        newclassdict: Additional training data.
        preprocess_and_tokenize: Function to preprocess text. Default: tokenize.

    Returns:
        Tuple of (updated_corpus, new_corpus).
    """
    if preprocess_and_tokenize is None:
        preprocess_and_tokenize = tokenize

    newdoc = [preprocess_and_tokenize(' '.join(newclassdict[classlabel])) for classlabel in sorted(newclassdict.keys())]
    newcorpus = [dictionary.doc2bow(doctokens) for doctokens in newdoc]
    corpus += newcorpus

    return corpus, newcorpus


def tokens_to_fracdict(tokens: list[str]) -> dict[str, float]:
    """Convert tokens to normalized frequency dictionary.

    Args:
        tokens: List of tokens.

    Returns:
        Dictionary with tokens as keys and normalized frequencies as values.
    """
    cntdict = Counter(tokens)
    totalcnt = sum(cntdict.values())
    return {token: cnt / totalcnt for token, cnt in cntdict.items()}
