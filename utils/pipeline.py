import re
import nltk
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from collections import defaultdict, Counter
from functools import lru_cache
from unidecode import unidecode
from nltk.tokenize.treebank import TreebankWordDetokenizer


def regex_cleaner(raw_text,
            song_headers=True, 
            no_emojis = True, 
            no_hashtags = True,
            hashtag_retain_words = True,
            no_newlines = True,
            no_urls = True,
            no_punctuation = True,
            no_html = True, 
            no_repeat = True):


    # Patterns
    newline_pattern = "(\\n)"
    song_headers_pattern = "(\[.*?\]|\((?:Chorus|Verse|Bridge|Hook|Intro|Outro|Pre-Chorus)[^)]*\))"
    hashtags_at_pattern = "([#\@\u0040\uFF20\uFE6B])"
    hashtags_ats_and_word_pattern = "([#@]\w+)"
    emojis_pattern = "([\U00010000-\U0010ffff\u2600-\u27ff])"
    url_pattern = "(?:\w+:\/{2})?(?:www)?(?:\.)?([a-z\d]+)(?:\.)([a-z\d\.]{2,})(\/[a-zA-Z\/\d]+)?" 
    punctuation_pattern = "[\u0021-\u0026\u0028-\u002C\u002E-\u002F\u003A-\u003F\u005B-\u005F\u2010-\u2028\ufeff`]+"
    html_pattern = "<[^>]+>|&(?:amp|quot|lt|gt|nbsp);"
    repeat_pattern = "((?:\[|\()?\s*[xX]\d+\s*(?:\]|\))?)"

    clean_text = raw_text

    if song_headers:
        clean_text = re.sub(song_headers_pattern,"",clean_text)

    if no_emojis:
        clean_text = re.sub(emojis_pattern,"",clean_text)

    if no_hashtags:
        if hashtag_retain_words:
            clean_text = re.sub(hashtags_at_pattern,"",clean_text)
        else:
            clean_text = re.sub(hashtags_ats_and_word_pattern,"",clean_text)
        
    if no_newlines:
        clean_text = re.sub(newline_pattern," ",clean_text)

    if no_urls:
        clean_text = re.sub(url_pattern,"",clean_text)
    
    if no_punctuation:
        clean_text = re.sub(punctuation_pattern,"",clean_text)

    if no_html:
        clean_text = re.sub(html_pattern,"", clean_text)

    if no_repeat:
        clean_text =re.sub(repeat_pattern,"", clean_text)

    return clean_text


_WORDNET_LEMMATIZER = nltk.stem.WordNetLemmatizer()


@lru_cache(maxsize=250_000)
def _lemmatize_cached(token, list_pos):
    for pos in list_pos:
        token = _WORDNET_LEMMATIZER.lemmatize(token, pos)
    return token


def lemmatize_all(token, list_pos=("n", "v", "a", "r", "s")):
    # Cache repeated lyric tokens; the returned lemmas are identical to the
    # uncached five-pass WordNet normalization used in the experiments.
    return _lemmatize_cached(token, tuple(list_pos))

def expand_contractions(text):
    text = re.sub("'m"," am",text)
    text = re.sub(r"\bain['\u2019]t\b", "aint", text, flags=re.IGNORECASE)
    text = re.sub(r"\bcan['\u2019]t\b", "can not", text, flags=re.IGNORECASE)
    text = re.sub(r"\bwon['\u2019]t\b", "will not", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(\w+)n['\u2019]t\b", r"\1 not", text, flags=re.IGNORECASE)
    return text

def main_pipeline(raw_text, 
                  expand_apostrophes = True,
                  print_output = False, 
                  no_stopwords = True,
                  custom_stopwords = [],
                  convert_diacritics = True, 
                  lowercase = True, 
                  lemmatized = True,
                  list_pos = ["n","v","a","r","s"],
                  stemmed = False, 
                  pos_tags_list = "no_pos",
                  tokenized_output = False,
                  **kwargs):
    
    if expand_apostrophes:
        raw_text = expand_contractions(raw_text)

    clean_text = regex_cleaner(raw_text, **kwargs)
    tokenized_text = nltk.tokenize.word_tokenize(clean_text)

    if no_stopwords:
        stopwords = set(nltk.corpus.stopwords.words("english") + custom_stopwords)
        stopwords.difference_update({"no", "not", "nor", "never"})
        tokenized_text = [item for item in tokenized_text if item.lower() not in stopwords]
    
    if convert_diacritics:
        tokenized_text = [unidecode(token) for token in tokenized_text]

    if lowercase:
        tokenized_text = [item.lower() for item in tokenized_text]

    if lemmatized:
        tokenized_text = [lemmatize_all(token, list_pos=list_pos) for token in tokenized_text]
    
    if stemmed:
        porterstemmer = nltk.stem.PorterStemmer()
        tokenized_text = [porterstemmer.stem(token) for token in tokenized_text]

    if pos_tags_list == "pos_list" or pos_tags_list == "pos_tuples" or pos_tags_list == "pos_dictionary":
        pos_tuples = nltk.tag.pos_tag(tokenized_text)
        pos_tags = [pos[1] for pos in pos_tuples]

    if print_output:
        print(raw_text)
        print(tokenized_text)
    
    if pos_tags_list == "pos_list":
        return (tokenized_text, pos_tags)
    elif pos_tags_list == "pos_tuples":
        return pos_tuples   
    
    else:
        if tokenized_output:
            return tokenized_text
        else:
            detokenizer = TreebankWordDetokenizer()
            detokens = detokenizer.detokenize(tokenized_text)
            return str(detokens)
        