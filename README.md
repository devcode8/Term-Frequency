# Term Frequency-Based Document Ranking System

A web-based document ranking system that combines Term Frequency-Inverse Document Frequency (TF-IDF) analysis with Markov Chain methodology to improve upon traditional PageRank algorithms.

## 🌟 Features

- **Advanced Text Processing**: Removes stop words and extracts "pure terms" from queries
- **Dual Ranking System**: Combines TF-IDF scoring with Markov Chain-based ranking
- **Interactive Web Interface**: Built with Streamlit for easy searching and visualization
- **Document Management**: Upload and manage custom documents
- **Comparative Analysis**: Compare different ranking methodologies
- **Real-time Visualization**: Charts and graphs showing ranking scores and term frequencies

## 🚀 Installation

1. Clone or download this repository
2. Install required dependencies:
```bash
pip install -r requirements.txt
```

3. Download NLTK data (will happen automatically on first run):
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

## 📊 Usage

### Running the Application

```bash
streamlit run app.py
```

The application will open in your web browser at `http://localhost:8501`

### Basic Search

1. Enter your search query in the search box
2. Click "🔍 Search" to get ranked results
3. View detailed scoring information for each document
4. Click "👁️ View Full Document" to see complete document content

### Comparing Ranking Methods

1. Enter a search query
2. Click "📊 Compare Methods" to see TF-IDF vs Markov Chain rankings
3. Analyze the differences in document ordering

### Adding Documents

1. Use the sidebar to upload new text documents
2. Documents are automatically processed and added to the repository
3. New documents become immediately searchable

## 🧠 How It Works

### Text Preprocessing
- Removes common stop words (is, am, was, were, it, there, etc.)
- Filters out overly frequent terms that appear in >10% of documents
- Applies stemming to normalize word forms
- Extracts "pure terms" for more accurate matching

### TF-IDF Scoring
- Calculates term frequency within each document
- Computes inverse document frequency across the corpus
- Generates relevance scores based on term importance

### Markov Chain Ranking
- Builds a transition matrix based on document similarities
- Applies PageRank-style algorithm with damping factor
- Considers both term overlap and frequency similarities

### Final Ranking
The final score combines both methods:
- 60% TF-IDF score
- 40% Markov Chain (PageRank) score

## 📁 Project Structure

```
webdocssummarization/
├── app.py                    # Main Streamlit application
├── document_processor.py     # Text preprocessing and TF-IDF calculation
├── markov_ranking.py        # Markov Chain ranking algorithm
├── search_engine.py         # Main search functionality
├── document_repository.py   # Document storage and management
├── requirements.txt         # Python dependencies
├── README.md               # Project documentation
└── sample_documents/       # Sample text documents
    ├── doc1.txt           # Machine Learning & AI
    ├── doc2.txt           # Web Development
    ├── doc3.txt           # Data Science
    ├── doc4.txt           # Cybersecurity
    ├── doc5.txt           # Cloud Computing
    ├── doc6.txt           # Software Engineering
    ├── doc7.txt           # Database Systems
    └── doc8.txt           # Mobile Development
```

## 🔬 Technical Details

### Document Processing
- **Stop Word Removal**: Enhanced list including domain-specific terms
- **Pure Term Extraction**: Filters terms based on corpus frequency
- **Stemming**: Porter Stemmer for word normalization
- **TF-IDF Calculation**: Standard implementation with logarithmic IDF

### Markov Chain Implementation
- **Similarity Matrix**: Based on Jaccard similarity and term frequency overlap
- **Transition Probabilities**: Normalized similarity scores
- **PageRank Algorithm**: Iterative calculation with configurable damping factor
- **Convergence**: Stops when change falls below tolerance threshold

### Performance Features
- **Efficient Search**: Optimized for medium-sized document collections
- **Caching**: In-memory storage for fast retrieval
- **Scalability**: Modular design allows for database integration

## 📈 Sample Queries

Try these example queries to see the system in action:

- "machine learning algorithms"
- "web development frameworks"
- "database management systems"
- "cybersecurity threats"
- "cloud computing services"
- "data science analytics"

## 🛠️ Customization

### Adding More Documents
Place `.txt` files in the `sample_documents/` directory or use the web interface to upload documents.

### Adjusting Ranking Weights
Modify the combination weights in `markov_ranking.py`:
```python
combined_score = 0.6 * tfidf + 0.4 * pagerank  # Adjust these weights
```

### Tuning Markov Chain Parameters
Adjust parameters in `MarkovChainRanker.__init__()`:
- `damping_factor`: Controls random walk probability (default: 0.85)
- `max_iterations`: Maximum iterations for convergence (default: 100)
- `tolerance`: Convergence threshold (default: 1e-6)

## 📚 Research Background

This implementation is based on research in web document ranking that combines traditional term frequency analysis with graph-based ranking algorithms. The approach addresses limitations of pure keyword matching by incorporating document relationships and probability-based scoring.

Key concepts:
- **Term Frequency Analysis**: Measures relevance based on word occurrence
- **Markov Chain Theory**: Models document relationships as probability transitions
- **PageRank Integration**: Applies web ranking concepts to document search
- **Pure Term Extraction**: Focuses on meaningful, non-trivial search terms

## 🔧 Troubleshooting

### Common Issues

1. **NLTK Data Missing**: Run `nltk.download('punkt')` and `nltk.download('stopwords')`
2. **Import Errors**: Ensure all requirements are installed with `pip install -r requirements.txt`
3. **Empty Results**: Check that documents contain the search terms and aren't filtered out as stop words
4. **Slow Performance**: For large document collections, consider implementing database storage

### Performance Tips

- Keep individual documents under 10,000 words for optimal performance
- Use specific search terms rather than very common words
- Regularly clean up the document repository to maintain speed

## 📝 License

This project is provided as-is for educational and research purposes.

## 🤝 Contributing

Feel free to submit issues, feature requests, or improvements to enhance the system's functionality.