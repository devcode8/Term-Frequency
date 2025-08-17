from typing import List, Dict, Tuple, Optional
import time
from document_repository import DocumentRepository
from markov_ranking import MarkovChainRanker
from document_processor import DocumentProcessor

class SearchEngine:
    def __init__(self, repository: DocumentRepository = None):
        self.repository = repository or DocumentRepository()
        self.ranker = MarkovChainRanker()
        self.processor = DocumentProcessor()
        self.search_history = []
    
    def search(self, query: str, max_results: int = 10, selected_doc_ids: List[str] = None) -> Dict:
        """
        Perform search and return ranked results
        """
        start_time = time.time()
        
        if not query.strip():
            return {
                'query': query,
                'results': [],
                'search_time': 0,
                'total_documents': len(self.repository.documents),
                'method': 'empty_query'
            }
        
        # Use selected documents if provided, otherwise use all
        if selected_doc_ids:
            documents = []
            document_ids = []
            for doc_id in selected_doc_ids:
                doc_content = self.repository.get_document(doc_id)
                if doc_content:
                    documents.append(doc_content)
                    document_ids.append(doc_id)
        else:
            documents = self.repository.get_document_list()
            document_ids = self.repository.get_document_ids()
        
        if not documents:
            return {
                'query': query,
                'results': [],
                'search_time': time.time() - start_time,
                'total_documents': 0,
                'method': 'no_documents'
            }
        
        # Get ranked results using Markov Chain algorithm
        ranked_results = self.ranker.rank_documents(documents, query, document_ids)
        
        # Filter results with score > 0 and limit to max_results
        filtered_results = [(doc_id, score, details) for doc_id, score, details in ranked_results 
                          if score > 0][:max_results]
        
        # Prepare detailed results
        detailed_results = []
        for doc_id, score, score_details in filtered_results:
            document_content = self.repository.get_document(doc_id)
            metadata = self.repository.get_metadata(doc_id)
            
            # Get document preview
            preview = self.get_document_preview(document_content, query)
            
            # Get ranking explanation
            explanation = self.ranker.get_ranking_explanation(
                document_content, query, documents
            )
            
            result_item = {
                'document_id': doc_id,
                'title': metadata.get('title', 'Untitled') if metadata else 'Untitled',
                'score': score,
                'score_details': score_details,
                'preview': preview,
                'explanation': explanation,
                'metadata': metadata,
                'content_length': len(document_content) if document_content else 0
            }
            
            detailed_results.append(result_item)
        
        search_time = time.time() - start_time
        
        # Store search in history
        search_record = {
            'query': query,
            'timestamp': time.time(),
            'results_count': len(detailed_results),
            'search_time': search_time
        }
        self.search_history.append(search_record)
        
        return {
            'query': query,
            'results': detailed_results,
            'search_time': search_time,
            'total_documents': len(documents),
            'matching_documents': len(filtered_results),
            'method': 'markov_chain_ranking'
        }
    
    def get_document_preview(self, content: str, query: str, max_length: int = 200) -> Dict:
        """
        Get document preview with highlighted query terms
        """
        if not content:
            return {'text': '', 'highlighted_terms': []}
        
        query_terms = self.processor.extract_pure_terms(query)
        
        # Find the best snippet containing query terms
        content_lower = content.lower()
        best_start = 0
        max_term_count = 0
        
        # Look for the section with most query terms
        words = content.split()
        for i in range(0, len(words), 20):  # Check every 20 words
            snippet = ' '.join(words[i:i+40])  # 40-word snippets
            snippet_lower = snippet.lower()
            
            term_count = sum(1 for term in query_terms if term in snippet_lower)
            if term_count > max_term_count:
                max_term_count = term_count
                best_start = i
        
        # Extract the best snippet
        snippet_words = words[best_start:best_start+40]
        snippet = ' '.join(snippet_words)
        
        if len(snippet) > max_length:
            snippet = snippet[:max_length] + "..."
        
        # Find highlighted terms
        highlighted_terms = []
        snippet_lower = snippet.lower()
        for term in query_terms:
            if term in snippet_lower:
                highlighted_terms.append(term)
        
        return {
            'text': snippet,
            'highlighted_terms': highlighted_terms,
            'term_count': len(highlighted_terms)
        }
    
    def compare_ranking_methods(self, query: str, selected_doc_ids: List[str] = None) -> Dict:
        """
        Compare Markov Chain ranking with simple TF-IDF ranking
        """
        # Use selected documents if provided, otherwise use all
        if selected_doc_ids:
            documents = []
            document_ids = []
            for doc_id in selected_doc_ids:
                doc_content = self.repository.get_document(doc_id)
                if doc_content:
                    documents.append(doc_content)
                    document_ids.append(doc_id)
        else:
            documents = self.repository.get_document_list()
            document_ids = self.repository.get_document_ids()
        
        if not documents:
            return {'error': 'No documents available for comparison'}
        
        query_terms = self.processor.extract_pure_terms(query, documents)
        
        # Simple TF-IDF ranking
        tfidf_results = []
        for i, doc in enumerate(documents):
            tfidf_score = self.processor.calculate_tfidf_score(doc, query_terms, documents)
            tfidf_results.append((document_ids[i], tfidf_score))
        
        tfidf_results.sort(key=lambda x: x[1], reverse=True)
        
        # Markov Chain ranking
        markov_results = self.ranker.rank_documents(documents, query, document_ids)
        
        # Prepare comparison data
        comparison = {
            'query': query,
            'query_terms': query_terms,
            'tfidf_ranking': tfidf_results[:10],
            'markov_ranking': [(doc_id, score) for doc_id, score, _ in markov_results[:10]],
            'differences': []
        }
        
        # Find ranking differences
        tfidf_order = [doc_id for doc_id, _ in tfidf_results[:10]]
        markov_order = [doc_id for doc_id, _, _ in markov_results[:10]]
        
        for i, doc_id in enumerate(markov_order):
            tfidf_pos = tfidf_order.index(doc_id) if doc_id in tfidf_order else -1
            if tfidf_pos != i:
                comparison['differences'].append({
                    'document_id': doc_id,
                    'tfidf_position': tfidf_pos + 1 if tfidf_pos >= 0 else 'Not in top 10',
                    'markov_position': i + 1
                })
        
        return comparison
    
    def get_search_statistics(self) -> Dict:
        """
        Get search engine statistics
        """
        if not self.search_history:
            return {
                'total_searches': 0,
                'average_search_time': 0,
                'most_common_terms': [],
                'recent_searches': []
            }
        
        total_searches = len(self.search_history)
        avg_time = sum(s['search_time'] for s in self.search_history) / total_searches
        
        # Count query terms
        all_terms = []
        for search in self.search_history:
            query_terms = self.processor.extract_pure_terms(search['query'])
            all_terms.extend(query_terms)
        
        from collections import Counter
        term_counts = Counter(all_terms)
        most_common = term_counts.most_common(10)
        
        recent_searches = self.search_history[-10:]
        
        return {
            'total_searches': total_searches,
            'average_search_time': round(avg_time, 4),
            'most_common_terms': most_common,
            'recent_searches': recent_searches,
            'repository_stats': self.repository.get_document_statistics()
        }
    
    def get_document_details(self, doc_id: str) -> Optional[Dict]:
        """
        Get detailed information about a specific document
        """
        content = self.repository.get_document(doc_id)
        metadata = self.repository.get_metadata(doc_id)
        
        if not content:
            return None
        
        doc_stats = self.processor.get_document_statistics(content)
        
        return {
            'document_id': doc_id,
            'content': content,
            'metadata': metadata,
            'statistics': doc_stats,
            'word_count': doc_stats['word_count'],
            'unique_words': doc_stats['unique_words'],
            'content_preview': content[:500] + "..." if len(content) > 500 else content
        }