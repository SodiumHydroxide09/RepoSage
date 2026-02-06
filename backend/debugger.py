"""Debugger mode: analyze errors and suggest fixes."""

from typing import List, Tuple, Optional
from .vector_store import VectorStore
from .embeddings import EmbeddingModel
from .prompts import DEBUGGER_SYSTEM_PROMPT, DEBUGGER_USER_PROMPT_TEMPLATE
from .rag_chat import get_llm_provider, LLMProvider


class Debugger:
    """Debugger for analyzing errors and suggesting fixes."""
    
    def __init__(self, vector_store: VectorStore, embedding_model: EmbeddingModel,
                 llm_provider: Optional[LLMProvider] = None):
        """
        Initialize debugger.
        
        Args:
            vector_store: VectorStore instance
            embedding_model: EmbeddingModel instance
            llm_provider: LLMProvider instance (auto-detected if None)
        """
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.llm_provider = llm_provider or get_llm_provider()
    
    def analyze_error(self, error_trace: str, top_k: int = 10) -> Tuple[str, str, List[dict]]:
        """
        Analyze an error/stack trace and suggest a fix.
        
        Args:
            error_trace: Error message or stack trace
            top_k: Number of chunks to retrieve
            
        Returns:
            Tuple of (analysis, patch, citations)
        """
        if self.llm_provider is None:
            return (
                "Error: No LLM API key configured. Please set GEMINI_API_KEY or OPENAI_API_KEY environment variable.",
                "",
                []
            )
        
        # Extract file names and line numbers from error trace
        import re
        file_patterns = re.findall(r'File\s+["\']([^"\']+)["\']', error_trace)
        line_patterns = re.findall(r'line\s+(\d+)', error_trace)
        
        # Generate query embedding from error trace
        query_embedding = self.embedding_model.embed_text(error_trace)
        
        # Search for relevant chunks
        results = self.vector_store.search(query_embedding, top_k=top_k)
        
        # If we found specific files in the error, try to prioritize them
        if file_patterns:
            # Re-rank results to prioritize matching files
            prioritized_results = []
            other_results = []
            
            for chunk, distance in results:
                chunk_file_str = str(chunk.file_path)
                if any(fp in chunk_file_str for fp in file_patterns):
                    prioritized_results.append((chunk, distance))
                else:
                    other_results.append((chunk, distance))
            
            results = prioritized_results + other_results
        
        if not results:
            return (
                "No relevant code found in the codebase for this error.",
                "",
                []
            )
        
        # Build context from retrieved chunks
        context_parts = []
        citations = []
        
        for chunk, distance in results[:top_k]:
            context_parts.append(
                f"File: {chunk.file_path}\n"
                f"Lines: {chunk.start_line}-{chunk.end_line}\n"
                f"Language: {chunk.language}\n\n"
                f"{chunk.content}"
            )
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
        user_prompt = DEBUGGER_USER_PROMPT_TEMPLATE.format(
            error_trace=error_trace,
            context=context
        )
        
        # Get LLM response
        analysis = self.llm_provider.chat(DEBUGGER_SYSTEM_PROMPT, user_prompt)
        
        # Try to extract patch from analysis (look for diff markers)
        patch = self._extract_patch(analysis)
        
        return analysis, patch, citations
    
    def _extract_patch(self, analysis: str) -> str:
        """Extract diff-style patch from analysis if present."""
        import re
        
        # Look for diff markers
        diff_pattern = r'(```(?:diff|patch)?\n.*?```|^---.*?^\+{3}.*?^@@.*?^[\+\-].*?)(?=\n\n|\Z)'
        matches = re.findall(diff_pattern, analysis, re.MULTILINE | re.DOTALL)
        
        if matches:
            return matches[0].strip()
        
        # Look for lines starting with + or -
        lines = analysis.split('\n')
        patch_lines = []
        in_patch = False
        
        for line in lines:
            if line.strip().startswith(('+++', '---', '@@')):
                in_patch = True
                patch_lines.append(line)
            elif in_patch and (line.startswith('+') or line.startswith('-') or line.startswith(' ')):
                patch_lines.append(line)
            elif in_patch and not line.strip():
                patch_lines.append(line)
            elif in_patch and not (line.startswith('+') or line.startswith('-') or line.startswith(' ') or not line.strip()):
                break
        
        if patch_lines:
            return '\n'.join(patch_lines)
        
        return ""