import numpy as np
from typing import List, Dict, Tuple
from document_processor import DocumentProcessor

class MarkovChainRanker:
    def __init__(self, damping_factor: float = 0.85, max_iterations: int = 100, tolerance: float = 1e-6):
        self.damping_factor = damping_factor
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.processor = DocumentProcessor()
    
    def build_transition_matrix(self, documents: List[str], query_terms: List[str]) -> np.ndarray:
        """
        Build transition matrix based on document similarities and term frequencies
        """
        n_docs = len(documents)
        transition_matrix = np.zeros((n_docs, n_docs))
        
        doc_term_scores = []
        for doc in documents:
            tf_scores = self.processor.calculate_term_frequency(doc, query_terms)
            total_score = sum(tf_scores.values())
            doc_term_scores.append(total_score)
        
        for i in range(n_docs):
            for j in range(n_docs):
                if i != j:
                    similarity = self.calculate_document_similarity(
                        documents[i], documents[j], query_terms
                    )
                    transition_matrix[i][j] = similarity
        
        for i in range(n_docs):
            row_sum = np.sum(transition_matrix[i])
            if row_sum > 0:
                transition_matrix[i] = transition_matrix[i] / row_sum
            else:
                transition_matrix[i] = np.ones(n_docs) / n_docs
        
        return transition_matrix
    
    def calculate_document_similarity(self, doc1: str, doc2: str, query_terms: List[str]) -> float:
        """
        Calculate similarity between two documents based on query terms
        """
        doc1_tokens = set(self.processor.preprocess_text(doc1))
        doc2_tokens = set(self.processor.preprocess_text(doc2))
        
        query_set = set(query_terms)
        
        doc1_query_terms = doc1_tokens.intersection(query_set)
        doc2_query_terms = doc2_tokens.intersection(query_set)
        
        common_query_terms = doc1_query_terms.intersection(doc2_query_terms)
        
        if len(doc1_query_terms) == 0 and len(doc2_query_terms) == 0:
            return 0.0
        
        jaccard_similarity = len(common_query_terms) / len(doc1_query_terms.union(doc2_query_terms))
        
        term_freq_similarity = 0.0
        for term in common_query_terms:
            tf1 = self.processor.calculate_term_frequency(doc1, [term])[term]
            tf2 = self.processor.calculate_term_frequency(doc2, [term])[term]
            term_freq_similarity += min(tf1, tf2)
        
        return jaccard_similarity * 0.6 + term_freq_similarity * 0.4
    
    def calculate_pagerank_scores(self, documents: List[str], query_terms: List[str]) -> np.ndarray:
        """
        Calculate PageRank-style scores using Markov Chain
        """
        n_docs = len(documents)
        if n_docs == 0:
            return np.array([])
        
        transition_matrix = self.build_transition_matrix(documents, query_terms)
        
        scores = np.ones(n_docs) / n_docs
        
        for iteration in range(self.max_iterations):
            new_scores = (1 - self.damping_factor) / n_docs + \
                        self.damping_factor * np.dot(transition_matrix.T, scores)
            
            if np.linalg.norm(new_scores - scores, 1) < self.tolerance:
                break
            
            scores = new_scores
        
        return scores
    
    def rank_documents(self, documents: List[str], query: str, 
                      document_ids: List[str] = None) -> List[Tuple[str, float, Dict]]:
        """
        Rank documents using combined TF-IDF and Markov Chain approach
        """
        if not documents:
            return []
        
        if document_ids is None:
            document_ids = [f"doc_{i}" for i in range(len(documents))]
        
        query_terms = self.processor.extract_pure_terms(query, documents)
        
        if not query_terms:
            return [(doc_id, 0.0, {'tfidf': 0.0, 'pagerank': 0.0}) 
                   for doc_id in document_ids]
        
        tfidf_scores = []
        for doc in documents:
            tfidf_score = self.processor.calculate_tfidf_score(doc, query_terms, documents)
            tfidf_scores.append(tfidf_score)
        
        pagerank_scores = self.calculate_pagerank_scores(documents, query_terms)
        
        final_scores = []
        for i, (doc_id, tfidf, pagerank) in enumerate(zip(document_ids, tfidf_scores, pagerank_scores)):
            combined_score = 0.6 * tfidf + 0.4 * pagerank
            
            score_details = {
                'tfidf': float(tfidf),
                'pagerank': float(pagerank),
                'combined': float(combined_score),
                'matching_terms': len([term for term in query_terms 
                                     if term in self.processor.preprocess_text(documents[i])]),
                'query_terms': query_terms
            }
            
            final_scores.append((doc_id, combined_score, score_details))
        
        final_scores.sort(key=lambda x: x[1], reverse=True)
        return final_scores
    
    def get_ranking_explanation(self, document: str, query: str, 
                               all_documents: List[str]) -> Dict:
        """
        Provide explanation of how document was ranked
        """
        query_terms = self.processor.extract_pure_terms(query, all_documents)
        doc_tokens = self.processor.preprocess_text(document)
        
        matching_terms = [term for term in query_terms if term in doc_tokens]
        tf_scores = self.processor.calculate_term_frequency(document, query_terms)
        
        explanation = {
            'query_terms': query_terms,
            'matching_terms': matching_terms,
            'term_frequencies': tf_scores,
            'document_length': len(doc_tokens),
            'unique_terms': len(set(doc_tokens)),
            'coverage': len(matching_terms) / len(query_terms) if query_terms else 0
        }
        
        return explanation