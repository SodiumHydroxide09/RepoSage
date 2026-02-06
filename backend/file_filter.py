"""File filtering utilities to exclude heavy folders and filter by extensions."""

import os
from pathlib import Path
from typing import List, Set

# Folders to ignore
IGNORED_FOLDERS: Set[str] = {
    'node_modules', '.git', 'dist', 'build', '.venv', 'venv',
    '__pycache__', '.pytest_cache', '.mypy_cache', '.idea',
    '.vscode', '.DS_Store', 'target', 'bin', 'obj', '.next',
    'coverage', '.coverage', 'htmlcov', '.tox', 'env', 'ENV'
}

# Specific files to ignore (dependency locks, etc.)
IGNORED_FILES: Set[str] = {
    'package-lock.json',
    'yarn.lock',
    'pnpm-lock.yaml',
    'composer.lock'
}

# Extensions to include (removed generic .json)
ALLOWED_EXTENSIONS: Set[str] = {
    '.py', '.js', '.ts', '.java', '.cpp', '.c',
    '.md', '.yml', '.yaml', '.toml', '.txt'
}

# Max file size to index (200 KB)
MAX_FILE_SIZE = 200_000


def should_ignore_path(path: Path) -> bool:
    """Check if a path should be ignored."""

    # Ignore known bad filenames
    if path.name in IGNORED_FILES:
        return True

    # Ignore minified JS
    if path.name.endswith('.min.js'):
        return True

    # Ignore large files
    try:
        if path.is_file() and path.stat().st_size > MAX_FILE_SIZE:
            return True
    except Exception:
        return True

    # Ignore folders in path
    for part in path.parts:
        if part in IGNORED_FOLDERS:
            return True

    return False


def has_allowed_extension(path: Path) -> bool:
    """Check if file has an allowed extension."""
    return path.suffix.lower() in ALLOWED_EXTENSIONS


def filter_code_files(repo_path: Path) -> List[Path]:
    """
    Filter code files from a repository.
    """
    code_files: List[Path] = []

    if not repo_path.exists() or not repo_path.is_dir():
        return code_files

    for root, dirs, files in os.walk(repo_path):
        # Skip ignored directories
        dirs[:] = [d for d in dirs if d not in IGNORED_FOLDERS and not d.startswith('.')]

        root_path = Path(root)

        if should_ignore_path(root_path):
            continue

        for file in files:
            file_path = root_path / file

            if should_ignore_path(file_path):
                continue

            if has_allowed_extension(file_path):
                code_files.append(file_path)

    return code_files