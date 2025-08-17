import re
import string
from collections import Counter
from typing import List, Dict, Set
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
import numpy as np

class DocumentProcessor:
    def __init__(self):
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
        
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords')
        
        self.stop_words = set(stopwords.words('english'))
        self.stop_words.update(['is', 'am', 'was', 'were', 'it', 'there', 'the', 'a', 'an'])
        self.stemmer = PorterStemmer()
        
    def preprocess_text(self, text: str) -> List[str]:
        """
        Preprocess text by removing stop words, punctuation and converting to lowercase
        """
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        tokens = word_tokenize(text)
        
        processed_tokens = []
        for token in tokens:
            if (token not in self.stop_words and 
                len(token) > 2 and 
                token.isalpha()):
                processed_tokens.append(self.stemmer.stem(token))
        
        return processed_tokens
    
    def extract_pure_terms(self, query: str, document_corpus: List[str] = None) -> List[str]:
        """
        Extract pure terms from query by removing overly frequent terms
        """
        query_tokens = self.preprocess_text(query)
        
        if document_corpus:
            all_text = ' '.join(document_corpus)
            all_tokens = self.preprocess_text(all_text)
            token_freq = Counter(all_tokens)
            
            total_tokens = len(all_tokens)
            frequent_threshold = total_tokens * 0.1
            
            pure_terms = [token for token in query_tokens 
                         if token_freq.get(token, 0) < frequent_threshold]
        else:
            pure_terms = query_tokens
        
        return pure_terms
    
    def calculate_term_frequency(self, document: str, terms: List[str]) -> Dict[str, float]:
        """
        Calculate term frequency for given terms in document
        """
        doc_tokens = self.preprocess_text(document)
        doc_length = len(doc_tokens)
        
        if doc_length == 0:
            return {term: 0.0 for term in terms}
        
        term_counts = Counter(doc_tokens)
        tf_scores = {}
        
        for term in terms:
            tf_scores[term] = term_counts.get(term, 0) / doc_length
        
        return tf_scores
    
    def calculate_idf(self, terms: List[str], documents: List[str]) -> Dict[str, float]:
        """
        Calculate inverse document frequency for terms
        """
        num_docs = len(documents)
        idf_scores = {}
        
        for term in terms:
            doc_count = sum(1 for doc in documents if term in self.preprocess_text(doc))
            if doc_count > 0:
                idf_scores[term] = np.log(num_docs / doc_count)
            else:
                idf_scores[term] = 0.0
        
        return idf_scores
    
    def calculate_tfidf_score(self, document: str, query_terms: List[str], 
                             all_documents: List[str]) -> float:
        """
        Calculate TF-IDF score for document given query terms
        """
        tf_scores = self.calculate_term_frequency(document, query_terms)
        idf_scores = self.calculate_idf(query_terms, all_documents)
        
        tfidf_score = 0.0
        for term in query_terms:
            tfidf_score += tf_scores[term] * idf_scores[term]
        
        return tfidf_score
    
    def get_document_statistics(self, document: str) -> Dict:
        """
        Get basic statistics about a document
        """
        tokens = self.preprocess_text(document)
        word_count = len(tokens)
        unique_words = len(set(tokens))
        
        return {
            'word_count': word_count,
            'unique_words': unique_words,
            'vocabulary_richness': unique_words / word_count if word_count > 0 else 0
        }