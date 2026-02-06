"""RAG chat functionality with LLM integration."""

import os
from typing import List, Tuple, Optional
from .vector_store import VectorStore
from .embeddings import EmbeddingModel
from .prompts import CHAT_SYSTEM_PROMPT, CHAT_USER_PROMPT_TEMPLATE


class LLMProvider:
    """Abstract base class for LLM providers."""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
    
    def chat(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a chat response."""
        raise NotImplementedError

class GroqProvider(LLMProvider):
    """Groq API provider."""

    def __init__(self, api_key: str):
        super().__init__(api_key)
        from groq import Groq
        self.client = Groq(api_key=api_key)

        # Fast + good
        self.model = "llama-3.1-8b-instant"
        # Best quality (optional)
        # self.model = "llama-3.1-70b-versatile"

    def chat(self, system_prompt: str, user_prompt: str) -> str:
        """Generate response using Groq."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,
                max_tokens=1000,
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error calling Groq API: {str(e)}"
            
class GeminiProvider(LLMProvider):
    """Google Gemini API provider."""
    
    def __init__(self, api_key: str):
        super().__init__(api_key)
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-2.5-flash')
    
    def chat(self, system_prompt: str, user_prompt: str) -> str:
        """Generate response using Gemini."""
        try:
            full_prompt = f"{system_prompt}\n\n{user_prompt}"
            response = self.model.generate_content(full_prompt)
            return response.text
        except Exception as e:
            return f"Error calling Gemini API: {str(e)}"



def get_llm_provider() -> Optional[LLMProvider]:
    """
    Get LLM provider based on available API keys.
    Priority: GroqAI > GeminiAI 
    
    Returns:
        LLMProvider instance or None if no API key found
    """
    groq_key = os.getenv('GROQ_API_KEY')
    gemini_key = os.getenv('GEMINI_API_KEY')
   

    if groq_key:
        return GroqProvider(groq_key)
    elif gemini_key:
        return GeminiProvider(gemini_key)
    else:
        return None


class RAGChat:
    """RAG-based chat system for codebase queries."""
    
    def __init__(self, vector_store: VectorStore, embedding_model: EmbeddingModel, 
                 llm_provider: Optional[LLMProvider] = None):
        """
        Initialize RAG chat.
        
        Args:
            vector_store: VectorStore instance
            embedding_model: EmbeddingModel instance
            llm_provider: LLMProvider instance (auto-detected if None)
        """
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.llm_provider = llm_provider or get_llm_provider()
    
    def query(self, question: str, top_k: int = 5) -> Tuple[str, List[dict]]:
        """
        Query the codebase using RAG.
        
        Args:
            question: User question
            top_k: Number of chunks to retrieve
            
        Returns:
            Tuple of (answer, citations)
        """
        if self.llm_provider is None:
            return "Error: No LLM API key configured. Please set GEMINI_API_KEY or OPENAI_API_KEY environment variable.", []
        
        # Generate query embedding
        query_embedding = self.embedding_model.embed_text(question)
        
        # Search for relevant chunks
        results = self.vector_store.search(query_embedding, top_k=top_k)
        
        if not results:
            return "No relevant code found in the codebase.", []
        
        # Build context from retrieved chunks
        context_parts = []
        citations = []
        
        for chunk, distance in results:
            context_parts.append(f"File: {chunk.file_path}\nLines: {chunk.start_line}-{chunk.end_line}\n\n{chunk.content}")
            citations.append({
                'file_path': str(chunk.file_path),
                'chunk_id': chunk.chunk_id,
                'start_line': chunk.start_line,
                'end_line': chunk.end_line,
                'language': chunk.language,
                'distance': float(distance)
            })
        
        context = "\n\n---\n\n".join(context_parts)
        
        # Format prompt
        user_prompt = CHAT_USER_PROMPT_TEMPLATE.format(
            context=context,
            question=question
        )
        
        # Get LLM response
        answer = self.llm_provider.chat(CHAT_SYSTEM_PROMPT, user_prompt)
        
        return answer, citations