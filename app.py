import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from datetime import datetime
import os

from document_repository import DocumentRepository
from search_engine import SearchEngine

# Page configuration
st.set_page_config(
    page_title="Term Frequency Document Ranking System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'search_engine' not in st.session_state:
    # Initialize with empty repository
    repo = DocumentRepository(documents_dir="uploaded_documents")
    st.session_state.search_engine = SearchEngine(repository=repo)
if 'search_results' not in st.session_state:
    st.session_state.search_results = None
if 'selected_document' not in st.session_state:
    st.session_state.selected_document = None

def main():
    st.title("🔍 Term Frequency-Based Document Ranking System")
    st.markdown("*Enhanced with Markov Chain Methodology*")
    
    # Sidebar
    with st.sidebar:
        st.header("📊 System Overview")
        
        # Repository statistics
        repo_stats = st.session_state.search_engine.repository.get_document_statistics()
        all_docs = st.session_state.search_engine.repository.get_all_metadata()
        
        # All documents are uploaded documents since we don't have defaults
        uploaded_docs = list(all_docs.keys())
        
        st.metric("Total Documents", repo_stats['total_documents'])
        st.metric("Uploaded Documents", len(uploaded_docs))
        st.metric("Repository Size", f"{repo_stats['total_size_kb']} KB")
        
        # Search statistics
        search_stats = st.session_state.search_engine.get_search_statistics()
        st.metric("Total Searches", search_stats['total_searches'])
        if search_stats['total_searches'] > 0:
            st.metric("Avg Search Time", f"{search_stats['average_search_time']:.4f}s")
        
        st.markdown("---")
        
        # Initialize session state
        if 'selected_documents' not in st.session_state:
            st.session_state.selected_documents = []
        
        # Use all uploaded documents for searching
        st.session_state.selected_documents = uploaded_docs
        
        if uploaded_docs:
            st.success(f"✅ Ready to search in {len(uploaded_docs)} document(s)")
        else:
            st.warning("⚠️ Upload documents to start searching")
        
        st.markdown("---")
        
        # Document upload
        st.header("📝 Add Documents")
        uploaded_files = st.file_uploader(
            "Upload documents", 
            accept_multiple_files=True
        )
        
        if uploaded_files:
            st.write(f"📁 {len(uploaded_files)} file(s) selected")
            
            # Preview uploaded files
            with st.expander("📋 Preview Files"):
                for file in uploaded_files:
                    st.write(f"• {file.name} ({file.size} bytes)")
            
            if st.button("📤 Add All Documents"):
                success_count = 0
                error_count = 0
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for i, uploaded_file in enumerate(uploaded_files):
                    try:
                        # Update progress
                        progress = (i + 1) / len(uploaded_files)
                        progress_bar.progress(progress)
                        status_text.text(f"Processing {uploaded_file.name}...")
                        
                        # Try to read file content
                        try:
                            content = uploaded_file.read().decode('utf-8')
                        except UnicodeDecodeError:
                            try:
                                # Try with different encoding
                                uploaded_file.seek(0)
                                content = uploaded_file.read().decode('latin-1')
                            except Exception:
                                # Skip binary files or files that can't be decoded
                                error_count += 1
                                st.error(f"Cannot read {uploaded_file.name}: File encoding not supported")
                                continue
                        
                        # Extract document ID from filename (remove extension)
                        doc_id = os.path.splitext(uploaded_file.name)[0]
                        
                        success = st.session_state.search_engine.repository.add_document(
                            doc_id, content, save_to_file=True
                        )
                        
                        if success:
                            success_count += 1
                        else:
                            error_count += 1
                            
                    except Exception as e:
                        error_count += 1
                        st.error(f"Error processing {uploaded_file.name}: {str(e)}")
                
                # Clear progress indicators
                progress_bar.empty()
                status_text.empty()
                
                # Show results
                if success_count > 0:
                    st.success(f"✅ Successfully added {success_count} document(s)!")
                if error_count > 0:
                    st.error(f"❌ Failed to add {error_count} document(s)")
                
                if success_count > 0:
                    st.experimental_rerun()
        
        st.markdown("---")
        
        # Show documents
        if uploaded_docs:
            with st.expander("📄 Documents"):
                for doc_id in uploaded_docs:
                    metadata = st.session_state.search_engine.repository.get_metadata(doc_id)
                    if metadata:
                        doc_type = metadata.get('type', 'text').upper()
                        st.write(f"• **{metadata['title']}** ({doc_type})")
        
        st.markdown("---")
        
        # Methodology explanation
        with st.expander("🧠 How It Works"):
            st.markdown("""
            **Term Frequency Analysis:**
            - Removes stop words and common terms
            - Extracts "pure terms" from queries
            - Calculates TF-IDF scores
            
            **Markov Chain Ranking:**
            - Builds transition matrix based on document similarities
            - Applies PageRank-style algorithm
            - Combines TF-IDF with probability-based ranking
            
            **Final Score:** 60% TF-IDF + 40% Markov Chain
            """)
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Search interface
        st.header("🔎 Search Documents")
        
        search_query = st.text_input(
            "Enter your search query:",
            placeholder="e.g., machine learning algorithms, web development frameworks"
        )
        
        col_search, col_compare = st.columns([1, 1])
        
        with col_search:
            if st.button("🔍 Search", type="primary"):
                if search_query:
                    with st.spinner("Searching documents..."):
                        # Use selected documents for search
                        selected_docs = st.session_state.get('selected_documents', [])
                        if not selected_docs:
                            st.warning("⚠️ No documents selected for search")
                            results = None
                        else:
                            results = st.session_state.search_engine.search(
                                search_query, 
                                selected_doc_ids=selected_docs
                            )
                        st.session_state.search_results = results
                else:
                    st.warning("Please enter a search query")
        
        with col_compare:
            if st.button("📊 Compare Methods"):
                if search_query:
                    with st.spinner("Comparing ranking methods..."):
                        # Use selected documents for comparison
                        selected_docs = st.session_state.get('selected_documents', [])
                        if not selected_docs:
                            st.warning("⚠️ No documents selected for comparison")
                            comparison = None
                        else:
                            comparison = st.session_state.search_engine.compare_ranking_methods(
                                search_query,
                                selected_doc_ids=selected_docs
                            )
                        st.session_state.comparison_results = comparison
                else:
                    st.warning("Please enter a search query")
        
        # Show active document set info
        if st.session_state.get('selected_documents'):
            with st.expander("📂 Active Document Set", expanded=False):
                st.write(f"Currently searching in {len(st.session_state.selected_documents)} document(s):")
                for doc_id in st.session_state.selected_documents:
                    metadata = st.session_state.search_engine.repository.get_metadata(doc_id)
                    if metadata:
                        doc_type = metadata.get('type', 'text').upper()
                        st.write(f"• **{metadata['title']}** ({doc_type})")
        
        # Display search results
        if st.session_state.search_results:
            results = st.session_state.search_results
            
            st.markdown("---")
            st.subheader(f"📋 Search Results for: '{results['query']}'")
            
            # Search metadata
            col_meta1, col_meta2, col_meta3 = st.columns(3)
            with col_meta1:
                st.metric("Results Found", results['matching_documents'])
            with col_meta2:
                st.metric("Search Time", f"{results['search_time']:.4f}s")
            with col_meta3:
                st.metric("Total Documents", results['total_documents'])
            
            if results['results']:
                for i, result in enumerate(results['results']):
                    with st.container():
                        st.markdown(f"### {i+1}. {result['title']}")
                        
                        # Score information
                        col_score1, col_score2, col_score3 = st.columns([1, 1, 1])
                        with col_score1:
                            st.metric("Combined Score", f"{result['score']:.4f}")
                        with col_score2:
                            st.metric("TF-IDF Score", f"{result['score_details']['tfidf']:.4f}")
                        with col_score3:
                            st.metric("PageRank Score", f"{result['score_details']['pagerank']:.4f}")
                        
                        # Document preview
                        st.markdown("**Preview:**")
                        preview_text = result['preview']['text']
                        
                        # Highlight query terms in preview
                        highlighted_preview = preview_text
                        for term in result['preview']['highlighted_terms']:
                            highlighted_preview = highlighted_preview.replace(
                                term, f"**{term}**"
                            )
                        
                        st.markdown(highlighted_preview)
                        
                        # Additional information
                        with st.expander(f"📄 Details for {result['document_id']}"):
                            col_detail1, col_detail2 = st.columns(2)
                            
                            with col_detail1:
                                st.markdown("**Matching Information:**")
                                st.write(f"- Matching Terms: {result['score_details']['matching_terms']}")
                                st.write(f"- Query Terms: {', '.join(result['score_details']['query_terms'])}")
                                st.write(f"- Document Length: {result['content_length']} characters")
                            
                            with col_detail2:
                                st.markdown("**Term Analysis:**")
                                explanation = result['explanation']
                                st.write(f"- Coverage: {explanation['coverage']:.2%}")
                                st.write(f"- Unique Terms: {explanation['unique_terms']}")
                                st.write(f"- Document Words: {explanation['document_length']}")
                        
                        if st.button(f"👁️ View Full Document", key=f"view_{result['document_id']}"):
                            st.session_state.selected_document = result['document_id']
                        
                        st.markdown("---")
            else:
                st.info("No matching documents found. Try different search terms.")
    
    with col2:
        # Visualization and additional features
        if st.session_state.search_results and st.session_state.search_results['results']:
            st.header("📈 Score Visualization")
            
            results = st.session_state.search_results['results']
            
            # Create score comparison chart
            doc_ids = [r['document_id'] for r in results[:5]]  # Top 5 results
            tfidf_scores = [r['score_details']['tfidf'] for r in results[:5]]
            pagerank_scores = [r['score_details']['pagerank'] for r in results[:5]]
            combined_scores = [r['score'] for r in results[:5]]
            
            fig = go.Figure()
            fig.add_trace(go.Bar(name='TF-IDF', x=doc_ids, y=tfidf_scores))
            fig.add_trace(go.Bar(name='PageRank', x=doc_ids, y=pagerank_scores))
            fig.add_trace(go.Bar(name='Combined', x=doc_ids, y=combined_scores))
            
            fig.update_layout(
                title="Ranking Scores Comparison",
                xaxis_title="Documents",
                yaxis_title="Score",
                barmode='group',
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Term frequency analysis
            if results:
                st.subheader("🏷️ Query Terms Analysis")
                query_terms = results[0]['score_details']['query_terms']
                
                # Create term frequency chart across top documents
                term_data = []
                for result in results[:3]:  # Top 3 documents
                    explanation = result['explanation']
                    for term in query_terms:
                        freq = explanation['term_frequencies'].get(term, 0)
                        term_data.append({
                            'Document': result['document_id'],
                            'Term': term,
                            'Frequency': freq
                        })
                
                if term_data:
                    df_terms = pd.DataFrame(term_data)
                    fig_terms = px.bar(
                        df_terms, 
                        x='Term', 
                        y='Frequency', 
                        color='Document',
                        title="Term Frequencies in Top Documents"
                    )
                    st.plotly_chart(fig_terms, use_container_width=True)
        
        # Method comparison results
        if hasattr(st.session_state, 'comparison_results'):
            st.header("⚖️ Ranking Comparison")
            comparison = st.session_state.comparison_results
            
            if 'error' not in comparison:
                st.subheader("Top 5 Documents by Method")
                
                # Create comparison dataframe
                tfidf_top5 = comparison['tfidf_ranking'][:5]
                markov_top5 = comparison['markov_ranking'][:5]
                
                comparison_data = []
                for i in range(5):
                    if i < len(tfidf_top5):
                        comparison_data.append({
                            'Rank': i + 1,
                            'TF-IDF Method': tfidf_top5[i][0],
                            'TF-IDF Score': f"{tfidf_top5[i][1]:.4f}"
                        })
                    if i < len(markov_top5):
                        if i < len(comparison_data):
                            comparison_data[i]['Markov Method'] = markov_top5[i][0]
                            comparison_data[i]['Markov Score'] = f"{markov_top5[i][1]:.4f}"
                        else:
                            comparison_data.append({
                                'Rank': i + 1,
                                'Markov Method': markov_top5[i][0],
                                'Markov Score': f"{markov_top5[i][1]:.4f}"
                            })
                
                df_comparison = pd.DataFrame(comparison_data)
                st.dataframe(df_comparison, use_container_width=True)
                
                # Show ranking differences
                if comparison['differences']:
                    st.subheader("📊 Ranking Differences")
                    for diff in comparison['differences'][:5]:
                        st.write(f"• **{diff['document_id']}**: TF-IDF rank {diff['tfidf_position']} → Markov rank {diff['markov_position']}")
    
    # Full document viewer
    if st.session_state.selected_document:
        st.markdown("---")
        st.header(f"📄 Document Viewer: {st.session_state.selected_document}")
        
        doc_details = st.session_state.search_engine.get_document_details(
            st.session_state.selected_document
        )
        
        if doc_details:
            col_doc1, col_doc2 = st.columns([3, 1])
            
            with col_doc1:
                # Check if document has HTML content
                metadata = doc_details['metadata']
                if metadata and metadata.get('type') == 'html' and 'html_content' in metadata:
                    st.markdown("**HTML Content:**")
                    # Display rendered HTML
                    st.components.v1.html(metadata['html_content'], height=500, scrolling=True)
                    
                    # Also show text version in an expander
                    with st.expander("📝 View as Text"):
                        st.text_area(
                            "Text Content",
                            doc_details['content'],
                            height=300,
                            disabled=True,
                            label_visibility="collapsed"
                        )
                else:
                    st.markdown("**Full Content:**")
                    st.text_area(
                        "Document Content",
                        doc_details['content'],
                        height=400,
                        disabled=True,
                        label_visibility="collapsed"
                    )
            
            with col_doc2:
                st.markdown("**Document Statistics:**")
                st.metric("Word Count", doc_details['word_count'])
                st.metric("Unique Words", doc_details['unique_words'])
                st.metric("Vocabulary Richness", f"{doc_details['statistics']['vocabulary_richness']:.3f}")
                
                if doc_details['metadata']:
                    st.markdown("**Metadata:**")
                    st.write(f"**Type:** {doc_details['metadata'].get('type', 'text').upper()}")
                    st.write(f"**Size:** {doc_details['metadata']['size']} bytes")
                    st.write(f"**Modified:** {doc_details['metadata']['modified'][:19]}")
        
        if st.button("❌ Close Document Viewer"):
            st.session_state.selected_document = None
            st.experimental_rerun()

if __name__ == "__main__":
    main()