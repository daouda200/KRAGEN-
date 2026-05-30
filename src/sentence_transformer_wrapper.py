"""
Sentence Transformers Wrapper
This module provides a replacement for OpenAI embeddings using Sentence Transformers (local and free).
"""

from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Union
import logging

logger = logging.getLogger(__name__)

class SentenceTransformerEmbedding:
    """
    A wrapper class to replace OpenAI embeddings with Sentence Transformers.
    
    This provides a free, local alternative to OpenAI's embedding API.
    """
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        """
        Initialize the Sentence Transformer model.
        
        Args:
            model_name: The name of the model to use. Options include:
                - 'all-MiniLM-L6-v2' (default, fast and efficient, 384 dimensions)
                - 'all-mpnet-base-v2' (higher quality, 768 dimensions)
                - 'multi-qa-mpnet-base-dot-v1' (optimized for questions)
        """
        logger.info(f"Loading Sentence Transformer model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        logger.info(f"Model loaded successfully. Embedding dimension: {self.model.get_sentence_embedding_dimension()}")
    
    def get_embedding(self, text: Union[str, List[str]], **kwargs) -> Union[List[float], List[List[float]]]:
        """
        Generate embeddings for the given text(s).
        
        Args:
            text: A string or list of strings to embed
            **kwargs: Additional arguments (for compatibility with OpenAI API)
        
        Returns:
            Embedding(s) as a list or list of lists
        """
        try:
            # Generate embeddings
            embeddings = self.model.encode(text, convert_to_numpy=True)
            
            # Convert to list format (compatible with OpenAI format)
            if isinstance(text, str):
                return embeddings.tolist()
            else:
                return embeddings.tolist()
        
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise
    
    def cosine_similarity(self, a: List[float], b: List[float]) -> float:
        """
        Calculate cosine similarity between two embeddings.
        
        Args:
            a: First embedding vector
            b: Second embedding vector
        
        Returns:
            Cosine similarity score
        """
        a_array = np.array(a)
        b_array = np.array(b)
        return np.dot(a_array, b_array) / (np.linalg.norm(a_array) * np.linalg.norm(b_array))
    
    def get_dimension(self) -> int:
        """
        Get the dimension of the embeddings.
        
        Returns:
            Embedding dimension
        """
        return self.model.get_sentence_embedding_dimension()


# Global instance for reuse
_global_embedding_model = None

def get_embedding_model(model_name: str = 'all-MiniLM-L6-v2') -> SentenceTransformerEmbedding:
    """
    Get or create a global embedding model instance.
    
    Args:
        model_name: The name of the model to use
    
    Returns:
        SentenceTransformerEmbedding instance
    """
    global _global_embedding_model
    
    if _global_embedding_model is None:
        _global_embedding_model = SentenceTransformerEmbedding(model_name)
    
    return _global_embedding_model