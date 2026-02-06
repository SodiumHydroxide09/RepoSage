# AI Codebase Chat + Debugger

A production-ready Streamlit application that enables intelligent codebase exploration using RAG (Retrieval Augmented Generation). Chat with your codebase, debug errors, and get AI-powered insights.

## Features

- **📥 Repository Loading**: Clone from GitHub URL or upload ZIP file
- **🔍 Intelligent Indexing**: Automatically filters and chunks code files
- **💬 RAG Chat**: Ask questions about your codebase with citations
- **🐛 Debugger Mode**: Paste errors/stack traces to get analysis, root cause, and suggested fixes with diff patches
- **📋 Repository Summary**: View entry points, dependencies, and AI-generated summaries
- **🔗 Citations**: Every answer includes file paths and chunk references

## Tech Stack

- **UI**: Streamlit
- **Vector DB**: FAISS (local)
- **Embeddings**: sentence-transformers (all-MiniLM-L6-v2)
- **LLM**: Supports Gemini API and OpenAI API
- **Language Support**: Python, JavaScript, TypeScript, Java, C/C++, Markdown, JSON, YAML, TOML

## Installation

1. **Clone or download this repository**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up API keys** (choose one):
   ```bash
   # For Gemini
   export GEMINI_API_KEY="your-gemini-api-key"
   
   # OR for OpenAI
   export OPENAI_API_KEY="your-openai-api-key"
   ```

## Usage

1. **Run the application**:
   ```bash
   streamlit run app.py
   ```

2. **Load a repository**:
   - Enter a GitHub URL in the sidebar, OR
   - Upload a ZIP file of your repository

3. **Index the repository**:
   - Click "📥 Index Repo" button
   - Wait for indexing to complete

4. **Start chatting**:
   - Go to "💬 Chat with Repo" tab
   - Ask questions about your codebase
   - View citations for each answer

5. **Use Debugger**:
   - Go to "🐛 Debugger" tab
   - Paste an error message or stack trace
   - Get analysis, root cause, and suggested fix with patch

6. **View Summary**:
   - Go to "📋 Repo Summary" tab
   - See entry points, dependencies, and AI-generated summary

## Project Structure

```
ai_codebase_chat/
├── app.py                 # Main Streamlit application
├── backend/
│   ├── repo_loader.py     # GitHub clone / ZIP extraction
│   ├── file_filter.py    # File filtering utilities
│   ├── chunker.py        # Code chunking logic
│   ├── embeddings.py     # Embedding generation
│   ├── vector_store.py   # FAISS vector store
│   ├── rag_chat.py       # RAG chat implementation
│   ├── debugger.py       # Error analysis and debugging
│   └── prompts.py        # LLM prompts
├── data/
│   ├── repos/            # Cloned/extracted repositories
│   └── indexes/          # FAISS indexes
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## Configuration

### File Filtering

The app automatically ignores:
- Heavy folders: `node_modules`, `.git`, `dist`, `build`, `.venv`, `venv`, `__pycache__`
- Hidden files and folders starting with `.`

### Supported File Extensions

- `.py`, `.js`, `.ts`, `.java`, `.cpp`, `.c`
- `.md`, `.json`, `.yml`, `.yaml`, `.toml`, `.txt`

## How It Works

1. **Repository Loading**: Clones from GitHub or extracts from ZIP
2. **File Filtering**: Filters code files by extension and ignores heavy folders
3. **Chunking**: Splits files into meaningful chunks (preserving structure for code files)
4. **Embedding**: Generates embeddings for each chunk using sentence-transformers
5. **Vector Storage**: Stores embeddings in FAISS for fast similarity search
6. **RAG Query**: Retrieves relevant chunks and uses LLM to generate answers
7. **Citations**: Always includes file paths and chunk references

## Screenshots

_Add screenshots here showing the UI, chat interface, and debugger mode._

## Limitations

- Requires an API key (Gemini or OpenAI) for LLM functionality
- Large repositories may take time to index
- FAISS index is stored locally (not suitable for very large codebases)

## Troubleshooting

- **"No API key found"**: Set `GEMINI_API_KEY` or `OPENAI_API_KEY` environment variable
- **Indexing fails**: Check repository path and file permissions
- **Slow indexing**: Large repositories may take several minutes

## License

MIT License

## Contributing

Contributions welcome! Please open an issue or submit a pull request.