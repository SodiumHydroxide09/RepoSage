"""FAISS vector store for storing and retrieving code chunks."""

import faiss
import numpy as np
import pickle
from pathlib import Path
from typing import List, Dict, Any, Tuple
from .chunker import CodeChunk


class VectorStore:
    """FAISS-based vector store for code chunks."""
    
    def __init__(self, index_path: Path = None):
        """
        Initialize vector store.
        
        Args:
            index_path: Path to save/load FAISS index
        """
        self.index_path = index_path
        self.index = None
        self.chunks: List[CodeChunk] = []
        self.dimension = None
        self.metadata: List[Dict[str, Any]] = []
    
    def initialize(self, dimension: int):
        """
        Initialize FAISS index.
        
        Args:
            dimension: Dimension of embeddings
        """
        self.dimension = dimension
        # Use L2 distance (Euclidean) - FAISS default
        self.index = faiss.IndexFlatL2(dimension)
    
    def add_chunks(self, chunks: List[CodeChunk], embeddings: np.ndarray):
        """
        Add chunks and their embeddings to the index.
        
        Args:
            chunks: List of CodeChunk objects
            embeddings: numpy array of embeddings (n_chunks, dimension)
        """
        if self.index is None:
            self.initialize(embeddings.shape[1])
        
        if embeddings.shape[0] != len(chunks):
            raise ValueError("Number of chunks must match number of embeddings")
        
        # Add embeddings to FAISS index
        self.index.add(embeddings.astype('float32'))
        
        # Store chunks and metadata
        self.chunks.extend(chunks)
        for chunk in chunks:
            self.metadata.append(chunk.to_dict())
    
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[CodeChunk, float]]:
        """
        Search for similar chunks.
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            
        Returns:
            List of tuples (CodeChunk, distance)
        """
        if self.index is None or self.index.ntotal == 0:
            return []
        
        # Reshape query embedding if needed
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        query_embedding = query_embedding.astype('float32')
        
        # Search
        distances, indices = self.index.search(query_embedding, min(top_k, self.index.ntotal))
        
        results = []
        for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
            if idx < len(self.chunks):
                results.append((self.chunks[idx], float(distance)))
        
        return results
    
    def save(self, path: Path = None):
        """
        Save index and metadata to disk.
        
        Args:
            path: Path to save to (uses self.index_path if None)
        """
        if path is None:
            path = self.index_path
        
        if path is None:
            raise ValueError("No path provided for saving")
        
        path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        index_file = path.with_suffix('.index')
        faiss.write_index(self.index, str(index_file))
        
        # Save metadata
        metadata_file = path.with_suffix('.pkl')
        with open(metadata_file, 'wb') as f:
            pickle.dump({
                'chunks': [chunk.to_dict() for chunk in self.chunks],
                'metadata': self.metadata,
                'dimension': self.dimension
            }, f)
    
    def load(self, path: Path = None):
        """
        Load index and metadata from disk.
        
        Args:
            path: Path to load from (uses self.index_path if None)
        """
        if path is None:
            path = self.index_path
        
        if path is None:
            raise ValueError("No path provided for loading")
        
        index_file = path.with_suffix('.index')
        metadata_file = path.with_suffix('.pkl')
        
        if not index_file.exists() or not metadata_file.exists():
            raise FileNotFoundError(f"Index files not found at {path}")
        
        # Load FAISS index
        self.index = faiss.read_index(str(index_file))
        
        # Load metadata
        with open(metadata_file, 'rb') as f:
            data = pickle.load(f)
            self.metadata = data['metadata']
            self.dimension = data['dimension']
            
            # Reconstruct chunks
            from .chunker import CodeChunk
            self.chunks = []
            for chunk_dict in data['chunks']:
                chunk = CodeChunk(
                    chunk_id=chunk_dict['chunk_id'],
                    file_path=Path(chunk_dict['file_path']),
                    content=chunk_dict['content'],
                    start_line=chunk_dict['start_line'],
                    end_line=chunk_dict['end_line'],
                    language=chunk_dict['language']
                )
                self.chunks.append(chunk)
    
    def clear(self):
        """Clear all data from the index."""
        self.index = None
        self.chunks = []
        self.metadata = []
        self.dimension = None
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the index."""
        return {
            'total_chunks': len(self.chunks),
            'index_size': self.index.ntotal if self.index is not None else 0,
            'dimension': self.dimension
        }