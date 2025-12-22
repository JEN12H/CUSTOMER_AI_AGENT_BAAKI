import hashlib
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union
from urllib.parse import urlparse

from langchain_core.documents import Document

from .config import RAGConfig, get_config

# Configure logging
logger = logging.getLogger(__name__)


# ============== Data Models ==============

@dataclass
class IngestionResult:
    """Result of a data ingestion operation."""
    success: bool
    documents: List[Document] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    stats: Dict = field(default_factory=dict)


# ============== PDF Loader ==============

class PDFLoader:
    """
    Load and extract text from PDF files using LangChain's PyMuPDFLoader.
    
    Features:
    - High-quality text extraction with layout preservation
    - Page-level metadata
    - Optional page-by-page splitting
    """
    
    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or get_config()
    
    def load(self, source: str, by_page: bool = True) -> List[Document]:
        """
        Load text from a PDF file.
        
        Args:
            source: Path to PDF file
            by_page: If True, returns one document per page
            
        Returns:
            List of LangChain Document objects
        """
        try:
            from langchain_community.document_loaders import PyMuPDFLoader
        except ImportError:
            raise ImportError("Install pymupdf: pip install pymupdf")
        
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {source}")
        
        # Check file size
        file_size_mb = path.stat().st_size / (1024 * 1024)
        if file_size_mb > self.config.max_file_size_mb:
            raise ValueError(f"File size ({file_size_mb:.1f}MB) exceeds limit")
        
        # Load using LangChain loader
        loader = PyMuPDFLoader(str(path))
        documents = loader.load()
        
        # Enrich metadata
        for i, doc in enumerate(documents):
            doc.metadata.update({
                "source_type": "pdf",
                "file_name": path.name,
                "file_size_mb": round(file_size_mb, 2),
                "ingested_at": datetime.now().isoformat(),
                "doc_id": self._generate_doc_id(str(path), i)
            })
        
        logger.info(f"Loaded PDF: {path.name} ({len(documents)} pages)")
        return documents
    
    def can_load(self, source: str) -> bool:
        """Check if source is a PDF file."""
        path = Path(source)
        return path.suffix.lower() == ".pdf" and path.exists()
    
    def _generate_doc_id(self, source: str, page: int) -> str:
        """Generate unique document ID."""
        content_hash = hashlib.md5(f"{source}:{page}".encode()).hexdigest()[:12]
        return f"pdf_{content_hash}"


# ============== Web Loader ==============

class WebLoader:
    """
    Load and extract content from web URLs using LangChain's WebBaseLoader.
    
    Features:
    - Automatic HTML parsing
    - Metadata extraction
    - Rate limiting support
    """
    
    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or get_config()
    
    def load(self, source: str) -> List[Document]:
        """
        Load content from a web URL.
        
        Args:
            source: URL to scrape
            
        Returns:
            List containing LangChain Document objects
        """
        try:
            from langchain_community.document_loaders import WebBaseLoader
        except ImportError:
            raise ImportError("Install required packages: pip install beautifulsoup4 lxml")
        
        if not self.can_load(source):
            raise ValueError(f"Invalid URL: {source}")
        
        # Load using LangChain WebBaseLoader
        loader = WebBaseLoader(
            web_paths=[source],
            requests_kwargs={"timeout": self.config.web_request_timeout}
        )
        documents = loader.load()
        
        # Enrich metadata
        parsed_url = urlparse(source)
        for doc in documents:
            doc.metadata.update({
                "source_type": "web",
                "url": source,
                "domain": parsed_url.netloc,
                "ingested_at": datetime.now().isoformat(),
                "doc_id": self._generate_doc_id(source)
            })
        
        logger.info(f"Loaded web page: {source}")
        return documents
    
    def load_multiple(self, urls: List[str]) -> List[Document]:
        """Load content from multiple URLs."""
        try:
            from langchain_community.document_loaders import WebBaseLoader
        except ImportError:
            raise ImportError("Install required packages: pip install beautifulsoup4 lxml")
        
        valid_urls = [url for url in urls if self.can_load(url)]
        
        if not valid_urls:
            return []
        
        loader = WebBaseLoader(
            web_paths=valid_urls,
            requests_kwargs={"timeout": self.config.web_request_timeout}
        )
        documents = loader.load()
        
        # Enrich metadata for each document
        for doc in documents:
            url = doc.metadata.get("source", "")
            parsed_url = urlparse(url)
            doc.metadata.update({
                "source_type": "web",
                "domain": parsed_url.netloc,
                "ingested_at": datetime.now().isoformat(),
                "doc_id": self._generate_doc_id(url)
            })
        
        logger.info(f"Loaded {len(documents)} web pages")
        return documents
    
    def can_load(self, source: str) -> bool:
        """Check if source is a valid URL."""
        try:
            result = urlparse(source)
            return all([result.scheme in ("http", "https"), result.netloc])
        except Exception:
            return False
    
    def _generate_doc_id(self, source: str) -> str:
        """Generate unique document ID."""
        content_hash = hashlib.md5(source.encode()).hexdigest()[:12]
        return f"web_{content_hash}"


# ============== Document Loader ==============

class DocumentLoader:
    """
    Load content from various document formats using LangChain loaders.
    
    Supports:
    - Plain text (.txt)
    - Markdown (.md)
    - Microsoft Word (.docx)
    - HTML (.html, .htm)
    """
    
    SUPPORTED_EXTENSIONS = {".txt", ".md", ".docx", ".doc", ".html", ".htm"}
    
    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or get_config()
    
    def load(self, source: str) -> List[Document]:
        """
        Load content from a document file.
        
        Args:
            source: Path to document file
            
        Returns:
            List of LangChain Document objects
        """
        path = Path(source)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {source}")
        
        extension = path.suffix.lower()
        
        # Route to appropriate LangChain loader
        if extension in (".txt", ".md"):
            documents = self._load_text(path)
        elif extension in (".docx", ".doc"):
            documents = self._load_docx(path)
        elif extension in (".html", ".htm"):
            documents = self._load_html(path)
        else:
            raise ValueError(f"Unsupported file type: {extension}")
        
        # Enrich metadata
        file_size_mb = path.stat().st_size / (1024 * 1024)
        for i, doc in enumerate(documents):
            doc.metadata.update({
                "source_type": extension.lstrip("."),
                "file_name": path.name,
                "file_size_mb": round(file_size_mb, 2),
                "ingested_at": datetime.now().isoformat(),
                "doc_id": self._generate_doc_id(str(path), i)
            })
        
        logger.info(f"Loaded document: {path.name}")
        return documents
    
    def _load_text(self, path: Path) -> List[Document]:
        """Load text/markdown file."""
        from langchain_community.document_loaders import TextLoader
        
        # Try different encodings
        for encoding in ["utf-8", "utf-8-sig", "latin-1", "cp1252"]:
            try:
                loader = TextLoader(str(path), encoding=encoding)
                return loader.load()
            except UnicodeDecodeError:
                continue
        
        raise ValueError("Could not decode file with supported encodings")
    
    def _load_docx(self, path: Path) -> List[Document]:
        """Load Word document."""
        try:
            from langchain_community.document_loaders import Docx2txtLoader
        except ImportError:
            raise ImportError("Install python-docx: pip install python-docx docx2txt")
        
        loader = Docx2txtLoader(str(path))
        return loader.load()
    
    def _load_html(self, path: Path) -> List[Document]:
        """Load HTML file."""
        from langchain_community.document_loaders import BSHTMLLoader
        
        loader = BSHTMLLoader(str(path))
        return loader.load()
    
    def can_load(self, source: str) -> bool:
        """Check if source is a supported document type."""
        path = Path(source)
        return path.suffix.lower() in self.SUPPORTED_EXTENSIONS and path.exists()
    
    def _generate_doc_id(self, source: str, index: int = 0) -> str:
        """Generate unique document ID."""
        content_hash = hashlib.md5(f"{source}:{index}".encode()).hexdigest()[:12]
        return f"doc_{content_hash}"


# ============== Directory Loader ==============

class DirectoryLoader:
    """
    Load all supported documents from a directory using LangChain.
    """
    
    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or get_config()
        self.pdf_loader = PDFLoader(config)
        self.doc_loader = DocumentLoader(config)
    
    def load(
        self,
        directory: str,
        recursive: bool = True,
        glob_pattern: str = "**/*"
    ) -> List[Document]:
        """
        Load all supported files from a directory.
        
        Args:
            directory: Path to directory
            recursive: Whether to search subdirectories
            glob_pattern: Glob pattern for file matching
            
        Returns:
            List of LangChain Document objects
        """
        from langchain_community.document_loaders import DirectoryLoader as LCDirectoryLoader
        from langchain_community.document_loaders import (
            PyMuPDFLoader,
            TextLoader,
            Docx2txtLoader
        )
        
        dir_path = Path(directory)
        if not dir_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")
        
        all_documents = []
        
        # Load different file types
        loaders_config = [
            ("**/*.pdf", PyMuPDFLoader),
            ("**/*.txt", TextLoader),
            ("**/*.md", TextLoader),
            ("**/*.docx", Docx2txtLoader),
        ]
        
        for pattern, loader_cls in loaders_config:
            try:
                loader = LCDirectoryLoader(
                    str(dir_path),
                    glob=pattern if recursive else pattern.replace("**/", ""),
                    loader_cls=loader_cls,
                    show_progress=True,
                    use_multithreading=True
                )
                documents = loader.load()
                
                # Enrich metadata
                for doc in documents:
                    doc.metadata["ingested_at"] = datetime.now().isoformat()
                    doc.metadata["source_type"] = Path(doc.metadata.get("source", "")).suffix.lstrip(".")
                
                all_documents.extend(documents)
                
            except Exception as e:
                logger.warning(f"Failed to load {pattern} files: {e}")
        
        logger.info(f"Loaded {len(all_documents)} documents from {directory}")
        return all_documents


# ============== Data Ingestion Pipeline ==============

class DataIngestionPipeline:
    """
    Unified pipeline for data ingestion from multiple sources.
    
    Automatically selects the appropriate LangChain loader based on
    the source type and handles batch processing.
    
    Usage:
        pipeline = DataIngestionPipeline()
        
        # Single source
        result = pipeline.ingest("path/to/file.pdf")
        
        # Multiple sources
        result = pipeline.ingest_batch([
            "path/to/file.pdf",
            "https://example.com/page",
            "path/to/doc.txt"
        ])
        
        # Directory
        result = pipeline.ingest_directory("path/to/docs")
    """
    
    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or get_config()
        
        # Initialize loaders
        self.pdf_loader = PDFLoader(config)
        self.web_loader = WebLoader(config)
        self.doc_loader = DocumentLoader(config)
        self.dir_loader = DirectoryLoader(config)
        
        # Track ingested documents
        self.ingested_docs: Dict[str, Document] = {}
    
    def ingest(self, source: str) -> IngestionResult:
        """
        Ingest a single source.
        
        Args:
            source: File path or URL to ingest
            
        Returns:
            IngestionResult with ingested documents
        """
        result = IngestionResult(success=False)
        
        try:
            # Determine loader and load
            if self.web_loader.can_load(source):
                documents = self.web_loader.load(source)
            elif self.pdf_loader.can_load(source):
                documents = self.pdf_loader.load(source)
            elif self.doc_loader.can_load(source):
                documents = self.doc_loader.load(source)
            else:
                result.errors.append(f"No loader available for: {source}")
                return result
            
            # Track and deduplicate
            for doc in documents:
                doc_id = doc.metadata.get("doc_id", str(hash(doc.page_content[:100])))
                if doc_id not in self.ingested_docs:
                    self.ingested_docs[doc_id] = doc
                    result.documents.append(doc)
            
            result.success = True
            result.stats = {
                "documents_ingested": len(result.documents),
                "total_characters": sum(len(d.page_content) for d in result.documents)
            }
            
        except Exception as e:
            result.errors.append(str(e))
            logger.error(f"Ingestion failed for {source}: {e}")
        
        return result
    
    def ingest_batch(self, sources: List[str]) -> IngestionResult:
        """
        Ingest multiple sources.
        
        Args:
            sources: List of file paths or URLs
            
        Returns:
            Combined IngestionResult
        """
        combined_result = IngestionResult(success=True)
        
        for source in sources:
            result = self.ingest(source)
            combined_result.documents.extend(result.documents)
            combined_result.errors.extend(result.errors)
            
            if not result.success:
                combined_result.success = False
        
        combined_result.stats = {
            "total_sources": len(sources),
            "successful_sources": len(sources) - len(combined_result.errors),
            "documents_ingested": len(combined_result.documents),
            "total_characters": sum(len(d.page_content) for d in combined_result.documents)
        }
        
        return combined_result
    
    def ingest_directory(
        self,
        directory: str,
        recursive: bool = True
    ) -> IngestionResult:
        """
        Ingest all supported files from a directory.
        """
        result = IngestionResult(success=False)
        
        try:
            documents = self.dir_loader.load(directory, recursive=recursive)
            
            for doc in documents:
                doc_id = doc.metadata.get("doc_id", str(hash(doc.page_content[:100])))
                if doc_id not in self.ingested_docs:
                    self.ingested_docs[doc_id] = doc
                    result.documents.append(doc)
            
            result.success = True
            result.stats = {
                "documents_ingested": len(result.documents),
                "total_characters": sum(len(d.page_content) for d in result.documents)
            }
            
        except Exception as e:
            result.errors.append(str(e))
            logger.error(f"Directory ingestion failed: {e}")
        
        return result
    
    def get_all_documents(self) -> List[Document]:
        """Get all ingested documents."""
        return list(self.ingested_docs.values())
    
    def clear(self):
        """Clear all ingested documents."""
        self.ingested_docs.clear()
        logger.info("Cleared all ingested documents")


# ============== Convenience Functions ==============

def load_pdf(path: str) -> List[Document]:
    """Convenience function to load a PDF file."""
    return PDFLoader().load(path)


def load_url(url: str) -> List[Document]:
    """Convenience function to load a web URL."""
    return WebLoader().load(url)


def load_urls(urls: List[str]) -> List[Document]:
    """Convenience function to load multiple web URLs."""
    return WebLoader().load_multiple(urls)


def load_document(path: str) -> List[Document]:
    """Convenience function to load a document file."""
    return DocumentLoader().load(path)


def load_directory(directory: str, recursive: bool = True) -> List[Document]:
    """Convenience function to load all files from a directory."""
    return DirectoryLoader().load(directory, recursive=recursive)


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    pipeline = DataIngestionPipeline()
    
    # Example: ingest multiple sources
    # result = pipeline.ingest_batch([
    #     "path/to/document.pdf",
    #     "https://example.com/article",
    #     "path/to/readme.md"
    # ])
    # print(f"Ingested {len(result.documents)} documents")
