import os
import json
from typing import List, Dict, Optional
from datetime import datetime
from bs4 import BeautifulSoup
import re

class DocumentRepository:
    def __init__(self, documents_dir: str = "sample_documents"):
        self.documents_dir = documents_dir
        self.documents = {}
        self.metadata = {}
        self.load_documents()
    
    def load_documents(self):
        """Load all documents from the documents directory"""
        if not os.path.exists(self.documents_dir):
            os.makedirs(self.documents_dir)
            return
        
        for filename in os.listdir(self.documents_dir):
            if filename.endswith(('.html', '.txt', '.md', '.csv', '.json', '.xml')):
                file_path = os.path.join(self.documents_dir, filename)
                try:
                    with open(file_path, 'r', encoding='utf-8') as file:
                        content = file.read()
                        doc_id = os.path.splitext(filename)[0]  # Remove extension
                        
                        # Check if file is HTML
                        if filename.endswith('.html') or self._is_html_content(content):
                            # Extract text content from HTML
                            text_content = self.extract_text_from_html(content)
                            self.documents[doc_id] = text_content
                            
                            # Store metadata including HTML content
                            stat = os.stat(file_path)
                            self.metadata[doc_id] = {
                                'filename': filename,
                                'size': stat.st_size,
                                'modified': datetime.fromtimestamp(stat.st_mtime).isoformat(),
                                'title': self.extract_title_from_html(content),
                                'html_content': content,
                                'type': 'html'
                            }
                        else:
                            # Handle as text file
                            self.documents[doc_id] = content
                            
                            # Store metadata
                            stat = os.stat(file_path)
                            self.metadata[doc_id] = {
                                'filename': filename,
                                'size': stat.st_size,
                                'modified': datetime.fromtimestamp(stat.st_mtime).isoformat(),
                                'title': self.extract_title(content),
                                'type': 'text'
                            }
                except Exception as e:
                    print(f"Error loading {filename}: {e}")
    
    def _is_html_content(self, content: str) -> bool:
        """Check if content is HTML"""
        content_lower = content.strip().lower()
        return (content_lower.startswith('<!doctype html') or 
                content_lower.startswith('<html') or
                '<html>' in content_lower or
                ('<title>' in content_lower and '<body>' in content_lower))
    
    def extract_text_from_html(self, html_content: str) -> str:
        """Extract clean text content from HTML"""
        try:
            soup = BeautifulSoup(html_content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
            
            # Get text and clean up whitespace
            text = soup.get_text()
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = ' '.join(chunk for chunk in chunks if chunk)
            
            return text
        except Exception as e:
            print(f"Error extracting text from HTML: {e}")
            return html_content
    
    def extract_title_from_html(self, html_content: str) -> str:
        """Extract title from HTML content"""
        try:
            soup = BeautifulSoup(html_content, 'html.parser')
            
            # Try to get title from <title> tag first
            title_tag = soup.find('title')
            if title_tag:
                title = title_tag.get_text().strip()
                # Remove " - Wikipedia" suffix if present
                title = re.sub(r'\s*-\s*Wikipedia$', '', title)
                return title
            
            # Fallback to first h1 tag
            h1_tag = soup.find('h1')
            if h1_tag:
                return h1_tag.get_text().strip()
            
            return "Untitled Document"
        except Exception as e:
            print(f"Error extracting title from HTML: {e}")
            return "Untitled Document"
    
    def extract_title(self, content: str) -> str:
        """Extract title from document content (first line) - for backward compatibility"""
        lines = content.strip().split('\n')
        if lines:
            return lines[0].strip()
        return "Untitled Document"
    
    def get_all_documents(self) -> Dict[str, str]:
        """Get all documents as a dictionary"""
        return self.documents.copy()
    
    def get_document(self, doc_id: str) -> Optional[str]:
        """Get a specific document by ID"""
        return self.documents.get(doc_id)
    
    def get_document_list(self) -> List[str]:
        """Get list of all document contents"""
        return list(self.documents.values())
    
    def get_document_ids(self) -> List[str]:
        """Get list of all document IDs"""
        return list(self.documents.keys())
    
    def get_metadata(self, doc_id: str) -> Optional[Dict]:
        """Get metadata for a specific document"""
        return self.metadata.get(doc_id)
    
    def get_all_metadata(self) -> Dict:
        """Get metadata for all documents"""
        return self.metadata.copy()
    
    def add_document(self, doc_id: str, content: str, save_to_file: bool = True) -> bool:
        """Add a new document to the repository"""
        try:
            self.documents[doc_id] = content
            
            if save_to_file:
                # Check if content is HTML
                is_html = self._is_html_content(content)
                filename = f"{doc_id}.{'html' if is_html else 'txt'}"
                file_path = os.path.join(self.documents_dir, filename)
                
                with open(file_path, 'w', encoding='utf-8') as file:
                    file.write(content)
                
                # Update metadata
                stat = os.stat(file_path)
                if is_html:
                    self.metadata[doc_id] = {
                        'filename': filename,
                        'size': stat.st_size,
                        'modified': datetime.fromtimestamp(stat.st_mtime).isoformat(),
                        'title': self.extract_title_from_html(content),
                        'html_content': content,
                        'type': 'html'
                    }
                    # Store extracted text for search
                    self.documents[doc_id] = self.extract_text_from_html(content)
                else:
                    self.metadata[doc_id] = {
                        'filename': filename,
                        'size': stat.st_size,
                        'modified': datetime.fromtimestamp(stat.st_mtime).isoformat(),
                        'title': self.extract_title(content),
                        'type': 'text'
                    }
            else:
                # Add temporary metadata for non-saved documents
                is_html = self._is_html_content(content)
                filename = f"{doc_id}.{'html' if is_html else 'txt'}"
                
                if is_html:
                    self.metadata[doc_id] = {
                        'filename': filename,
                        'size': len(content.encode('utf-8')),
                        'modified': datetime.now().isoformat(),
                        'title': self.extract_title_from_html(content),
                        'html_content': content,
                        'type': 'html'
                    }
                    # Store extracted text for search
                    self.documents[doc_id] = self.extract_text_from_html(content)
                else:
                    self.metadata[doc_id] = {
                        'filename': filename,
                        'size': len(content.encode('utf-8')),
                        'modified': datetime.now().isoformat(),
                        'title': self.extract_title(content),
                        'type': 'text'
                    }
            
            return True
        except Exception as e:
            print(f"Error adding document {doc_id}: {e}")
            return False
    
    def remove_document(self, doc_id: str, delete_file: bool = True) -> bool:
        """Remove a document from the repository"""
        try:
            if doc_id in self.documents:
                del self.documents[doc_id]
            
            if doc_id in self.metadata:
                if delete_file:
                    filename = self.metadata[doc_id]['filename']
                    file_path = os.path.join(self.documents_dir, filename)
                    if os.path.exists(file_path):
                        os.remove(file_path)
                
                del self.metadata[doc_id]
            
            return True
        except Exception as e:
            print(f"Error removing document {doc_id}: {e}")
            return False
    
    def search_documents(self, query: str) -> List[str]:
        """Simple text search in document contents"""
        query_lower = query.lower()
        matching_docs = []
        
        for doc_id, content in self.documents.items():
            if query_lower in content.lower():
                matching_docs.append(doc_id)
        
        return matching_docs
    
    def get_document_statistics(self) -> Dict:
        """Get repository statistics"""
        total_docs = len(self.documents)
        total_size = sum(len(content.encode('utf-8')) for content in self.documents.values())
        
        return {
            'total_documents': total_docs,
            'total_size_bytes': total_size,
            'total_size_kb': round(total_size / 1024, 2),
            'document_ids': list(self.documents.keys())
        }
    
    def reload_documents(self):
        """Reload all documents from the file system"""
        self.documents.clear()
        self.metadata.clear()
        self.load_documents()