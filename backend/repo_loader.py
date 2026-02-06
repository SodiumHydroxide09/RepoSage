"""Repository loading utilities: clone from GitHub or extract from ZIP."""

import os
import zipfile
import shutil
from pathlib import Path
from typing import Optional
import git
from urllib.parse import urlparse


def is_valid_github_url(url: str) -> bool:
    """Check if URL is a valid GitHub repository URL."""
    parsed = urlparse(url)
    return parsed.netloc in ['github.com', 'www.github.com'] and len(parsed.path.split('/')) >= 3


def clone_github_repo(repo_url: str, target_dir: Path) -> Optional[Path]:
    """
    Clone a GitHub repository to target directory.
    
    Args:
        repo_url: GitHub repository URL
        target_dir: Directory to clone into
        
    Returns:
        Path to cloned repository or None if failed
    """
    try:
        # Extract repo name from URL
        parsed = urlparse(repo_url)
        path_parts = [p for p in parsed.path.split('/') if p]
        
        if len(path_parts) < 2:
            return None
        
        repo_name = path_parts[-1].replace('.git', '')
        clone_path = target_dir / repo_name
        
        # Remove existing directory if it exists
        if clone_path.exists():
            shutil.rmtree(clone_path)
        
        # Clone repository
        git.Repo.clone_from(repo_url, str(clone_path), depth=1)
        
        return clone_path
    except Exception as e:
        print(f"Error cloning repository: {e}")
        return None


def extract_zip_file(zip_path: Path, target_dir: Path) -> Optional[Path]:
    """
    Extract a ZIP file to target directory.
    
    Args:
        zip_path: Path to ZIP file
        target_dir: Directory to extract into
        
    Returns:
        Path to extracted repository or None if failed
    """
    try:
        # Create a unique directory name based on zip filename
        zip_name = zip_path.stem
        extract_path = target_dir / zip_name
        
        # Remove existing directory if it exists
        if extract_path.exists():
            shutil.rmtree(extract_path)
        
        extract_path.mkdir(parents=True, exist_ok=True)
        
        # Extract ZIP file
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_path)
        
        # If extracted content is in a subdirectory, return that
        extracted_items = list(extract_path.iterdir())
        if len(extracted_items) == 1 and extracted_items[0].is_dir():
            return extracted_items[0]
        
        return extract_path
    except Exception as e:
        print(f"Error extracting ZIP file: {e}")
        return None


def load_repository(repo_url: Optional[str] = None, zip_file: Optional[bytes] = None, 
                   target_dir: Path = None) -> Optional[Path]:
    """
    Load a repository from GitHub URL or ZIP file.
    
    Args:
        repo_url: GitHub repository URL
        zip_file: ZIP file bytes (from Streamlit upload)
        target_dir: Target directory for cloning/extracting
        
    Returns:
        Path to loaded repository or None if failed
    """
    if target_dir is None:
        target_dir = Path(__file__).parent.parent / "data" / "repos"
    
    target_dir.mkdir(parents=True, exist_ok=True)
    
    if repo_url:
        if is_valid_github_url(repo_url):
            return clone_github_repo(repo_url, target_dir)
        else:
            print(f"Invalid GitHub URL: {repo_url}")
            return None
    
    elif zip_file:
        # Save uploaded file temporarily
        temp_zip = target_dir / "temp_upload.zip"
        with open(temp_zip, 'wb') as f:
            f.write(zip_file)
        
        result = extract_zip_file(temp_zip, target_dir)
        
        # Clean up temp file
        if temp_zip.exists():
            temp_zip.unlink()
        
        return result
    
    return None