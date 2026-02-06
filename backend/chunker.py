"""Code chunking utilities to split files into meaningful chunks."""

from pathlib import Path
from typing import List, Dict, Any
import re


class CodeChunk:
    """Represents a chunk of code with metadata."""
    
    def __init__(self, chunk_id: str, file_path: Path, content: str, 
                 start_line: int, end_line: int, language: str):
        self.chunk_id = chunk_id
        self.file_path = file_path
        self.content = content
        self.start_line = start_line
        self.end_line = end_line
        self.language = language
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert chunk to dictionary."""
        return {
            'chunk_id': self.chunk_id,
            'file_path': str(self.file_path),
            'content': self.content,
            'start_line': self.start_line,
            'end_line': self.end_line,
            'language': self.language
        }
    
    def get_metadata_text(self) -> str:
        """Get metadata as text for embedding."""
        return f"File: {self.file_path}\nLines: {self.start_line}-{self.end_line}\nLanguage: {self.language}\n\n{self.content}"


def detect_language(file_path: Path) -> str:
    """Detect programming language from file extension."""
    ext_to_lang = {
        '.py': 'python',
        '.js': 'javascript',
        '.ts': 'typescript',
        '.java': 'java',
        '.cpp': 'cpp',
        '.c': 'c',
        '.md': 'markdown',
        '.json': 'json',
        '.yml': 'yaml',
        '.yaml': 'yaml',
        '.toml': 'toml',
        '.txt': 'text'
    }
    return ext_to_lang.get(file_path.suffix.lower(), 'text')


def chunk_file(file_path: Path, chunk_size: int = 1000, overlap: int = 200) -> List[CodeChunk]:
    """
    Chunk a file into meaningful pieces.
    
    Args:
        file_path: Path to the file
        chunk_size: Target chunk size in characters
        overlap: Overlap between chunks in characters
        
    Returns:
        List of CodeChunk objects
    """
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
    except Exception as e:
        print(f"Error reading file {file_path}: {e}")
        return []
    
    if not content.strip():
        return []
    
    language = detect_language(file_path)
    chunks = []
    
    # For code files, try to chunk by functions/classes
    if language in ['python', 'javascript', 'typescript', 'java', 'cpp', 'c']:
        chunks = chunk_by_structure(file_path, content, language, chunk_size, overlap)
    else:
        # For text files, chunk by lines
        chunks = chunk_by_lines(file_path, content, language, chunk_size, overlap)
    
    return chunks


def chunk_by_structure(file_path: Path, content: str, language: str, 
                      chunk_size: int, overlap: int) -> List[CodeChunk]:
    """Chunk code files by functions/classes when possible."""
    lines = content.split('\n')
    chunks = []
    current_chunk_lines = []
    current_start_line = 1
    chunk_counter = 0
    
    i = 0
    while i < len(lines):
        line = lines[i]
        current_chunk_lines.append(line)
        
        # Check if we should create a chunk
        current_content = '\n'.join(current_chunk_lines)
        
        # If we've exceeded chunk size, try to break at function/class boundary
        if len(current_content) >= chunk_size:
            # Look backwards for a good break point
            break_point = find_break_point(current_chunk_lines, language)
            
            if break_point > 0:
                chunk_content = '\n'.join(current_chunk_lines[:break_point])
                chunk_id = f"{file_path.stem}_{chunk_counter}"
                
                chunks.append(CodeChunk(
                    chunk_id=chunk_id,
                    file_path=file_path,
                    content=chunk_content,
                    start_line=current_start_line,
                    end_line=current_start_line + break_point - 1,
                    language=language
                ))
                
                # Start new chunk with overlap
                overlap_lines = current_chunk_lines[max(0, break_point - overlap // 50):break_point]
                current_chunk_lines = overlap_lines + current_chunk_lines[break_point:]
                current_start_line = current_start_line + break_point - len(overlap_lines)
                chunk_counter += 1
            else:
                # Force break
                chunk_content = '\n'.join(current_chunk_lines)
                chunk_id = f"{file_path.stem}_{chunk_counter}"
                
                chunks.append(CodeChunk(
                    chunk_id=chunk_id,
                    file_path=file_path,
                    content=chunk_content,
                    start_line=current_start_line,
                    end_line=current_start_line + len(current_chunk_lines) - 1,
                    language=language
                ))
                
                current_chunk_lines = []
                current_start_line = i + 2
                chunk_counter += 1
        
        i += 1
    
    # Add remaining lines as final chunk
    if current_chunk_lines:
        chunk_content = '\n'.join(current_chunk_lines)
        chunk_id = f"{file_path.stem}_{chunk_counter}"
        
        chunks.append(CodeChunk(
            chunk_id=chunk_id,
            file_path=file_path,
            content=chunk_content,
            start_line=current_start_line,
            end_line=current_start_line + len(current_chunk_lines) - 1,
            language=language
        ))
    
    return chunks


def find_break_point(lines: List[str], language: str) -> int:
    """Find a good break point in code (end of function/class)."""
    # Look for common patterns that indicate end of block
    patterns = {
        'python': [r'^def ', r'^class ', r'^    def ', r'^    class '],
        'javascript': [r'^function ', r'^class ', r'^const .* = ', r'^export '],
        'typescript': [r'^function ', r'^class ', r'^export ', r'^const .* = '],
        'java': [r'^public ', r'^private ', r'^class ', r'^    public '],
        'cpp': [r'^[a-zA-Z].*\{$', r'^class ', r'^void ', r'^int '],
        'c': [r'^[a-zA-Z].*\{$', r'^void ', r'^int ', r'^struct ']
    }
    
    lang_patterns = patterns.get(language, [])
    
    # Look backwards from end for a good break point
    for i in range(len(lines) - 1, max(0, len(lines) - 20), -1):
        line = lines[i].strip()
        
        # Empty line or closing brace is a good break point
        if not line or line == '}' or line == '})':
            return i + 1
        
        # Check if next line starts a new function/class
        if i + 1 < len(lines):
            next_line = lines[i + 1]
            for pattern in lang_patterns:
                if re.match(pattern, next_line):
                    return i + 1
    
    return 0


def chunk_by_lines(file_path: Path, content: str, language: str, 
                  chunk_size: int, overlap: int) -> List[CodeChunk]:
    """Chunk text files by lines."""
    lines = content.split('\n')
    chunks = []
    chunk_counter = 0
    
    i = 0
    while i < len(lines):
        current_chunk_lines = []
        current_start_line = i + 1
        current_length = 0
        
        # Build chunk
        while i < len(lines) and current_length < chunk_size:
            line = lines[i]
            current_chunk_lines.append(line)
            current_length += len(line) + 1  # +1 for newline
            i += 1
        
        # Create chunk
        chunk_content = '\n'.join(current_chunk_lines)
        chunk_id = f"{file_path.stem}_{chunk_counter}"
        
        chunks.append(CodeChunk(
            chunk_id=chunk_id,
            file_path=file_path,
            content=chunk_content,
            start_line=current_start_line,
            end_line=current_start_line + len(current_chunk_lines) - 1,
            language=language
        ))
        
        chunk_counter += 1
        
        # Move back for overlap
        if i < len(lines):
            overlap_lines = max(0, overlap // 50)
            i = max(0, i - overlap_lines)
    
    return chunks


def chunk_repository(repo_path: Path) -> List[CodeChunk]:
    """
    Chunk all code files in a repository.
    
    Args:
        repo_path: Root path of the repository
        
    Returns:
        List of all CodeChunk objects
    """
    from .file_filter import filter_code_files
    
    code_files = filter_code_files(repo_path)
    all_chunks = []
    
    for file_path in code_files:
        chunks = chunk_file(file_path)
        all_chunks.extend(chunks)
    
    return all_chunks