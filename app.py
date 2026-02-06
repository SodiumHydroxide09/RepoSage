"""Main Streamlit application for AI Codebase Chat + Debugger."""

import streamlit as st
import os
from pathlib import Path
from typing import Optional
import json

# Backend imports
from backend.repo_loader import load_repository, is_valid_github_url
from backend.file_filter import filter_code_files
from backend.chunker import chunk_repository
from backend.embeddings import EmbeddingModel
from backend.vector_store import VectorStore
from backend.rag_chat import RAGChat, get_llm_provider
from backend.debugger import Debugger
from backend.prompts import SUMMARY_PROMPT_TEMPLATE


# Page config
st.set_page_config(
    page_title="AI Codebase Chat + Debugger",
    page_icon="🤖",
    layout="wide"
)

# Initialize session state
if 'repo_path' not in st.session_state:
    st.session_state.repo_path = None
if 'indexed' not in st.session_state:
    st.session_state.indexed = False
if 'vector_store' not in st.session_state:
    st.session_state.vector_store = None
if 'embedding_model' not in st.session_state:
    st.session_state.embedding_model = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'llm_provider' not in st.session_state:
    st.session_state.llm_provider = None


def detect_entry_points(repo_path: Path) -> list:
    """Detect entry points in the repository."""
    entry_point_files = [
        'main.py', 'app.py', 'index.py', '__main__.py',
        'index.js', 'server.js', 'app.js', 'main.js',
        'main.java', 'App.java', 'Main.java',
        'main.cpp', 'main.c'
    ]
    
    found = []
    for root, dirs, files in os.walk(repo_path):
        # Skip ignored directories
        dirs[:] = [d for d in dirs if d not in ['.git', 'node_modules', 'venv', '.venv', '__pycache__']]
        
        for file in files:
            if file in entry_point_files:
                found.append(Path(root) / file)
    
    return found


def read_dependencies(repo_path: Path) -> dict:
    """Read dependencies from package.json, requirements.txt, etc."""
    deps = {
        'python': [],
        'node': [],
        'java': [],
        'other': []
    }
    
    # Python requirements
    req_file = repo_path / 'requirements.txt'
    if req_file.exists():
        try:
            with open(req_file, 'r') as f:
                deps['python'] = [line.strip() for line in f if line.strip() and not line.startswith('#')]
        except:
            pass
    
    # Node package.json
    pkg_file = repo_path / 'package.json'
    if pkg_file.exists():
        try:
            with open(pkg_file, 'r') as f:
                pkg_data = json.load(f)
                deps['node'] = []
                if 'dependencies' in pkg_data:
                    deps['node'].extend(list(pkg_data['dependencies'].keys()))
                if 'devDependencies' in pkg_data:
                    deps['node'].extend(list(pkg_data['devDependencies'].keys()))
        except:
            pass
    
    # Java pom.xml (basic parsing)
    pom_file = repo_path / 'pom.xml'
    if pom_file.exists():
        try:
            with open(pom_file, 'r') as f:
                content = f.read()
                # Simple extraction - could be improved
                deps['java'] = ['Maven dependencies (see pom.xml)']
        except:
            pass
    
    return deps


def get_repo_summary(repo_path: Path, vector_store: VectorStore, llm_provider) -> str:
    """Generate repository summary using LLM."""
    if llm_provider is None:
        return "LLM not available for summary generation."
    
    # Get sample of code files
    code_files = filter_code_files(repo_path)
    entry_points = detect_entry_points(repo_path)
    dependencies = read_dependencies(repo_path)
    
    # Build context
    context_parts = []
    
    # Add entry points
    if entry_points:
        context_parts.append("Entry Points:")
        for ep in entry_points[:5]:
            context_parts.append(f"  - {ep}")
    
    # Add dependencies
    context_parts.append("\nDependencies:")
    for lang, deps in dependencies.items():
        if deps:
            context_parts.append(f"  {lang.upper()}: {', '.join(deps[:10])}")
    
    # Add file structure
    context_parts.append("\nFile Structure:")
    top_level = [f for f in repo_path.iterdir() if f.is_dir() and not f.name.startswith('.')]
    for folder in top_level[:10]:
        context_parts.append(f"  - {folder.name}/")
    
    # Add sample file contents
    context_parts.append("\nSample Files:")
    for file_path in code_files[:5]:
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()[:500]  # First 500 chars
                context_parts.append(f"\n{file_path}:\n{content}")
        except:
            pass
    
    context = "\n".join(context_parts)
    
    prompt = SUMMARY_PROMPT_TEMPLATE.format(context=context)
    
    try:
        summary = llm_provider.chat("You are a codebase analysis assistant.", prompt)
        return summary
    except Exception as e:
        return f"Error generating summary: {str(e)}"


def index_repository(repo_path: Path, progress_bar, status_text):
    """Index a repository: chunk files, create embeddings, store in vector DB."""
    try:
        # Initialize embedding model
        status_text.text("Loading embedding model...")
        embedding_model = EmbeddingModel()
        st.session_state.embedding_model = embedding_model
        
        # Chunk repository
        status_text.text("Chunking code files...")
        progress_bar.progress(0.2)
        chunks = chunk_repository(repo_path)
        
        if not chunks:
            return False, "No code files found to index."
        
        status_text.text(f"Found {len(chunks)} chunks. Creating embeddings...")
        progress_bar.progress(0.4)
        
        # Create embeddings
        chunk_texts = [chunk.get_metadata_text() for chunk in chunks]
        embeddings = embedding_model.embed_batch(chunk_texts)
        
        status_text.text("Storing in vector database...")
        progress_bar.progress(0.8)
        
        # Create and populate vector store
        index_path = Path(__file__).parent / "data" / "indexes" / repo_path.name
        vector_store = VectorStore(index_path=index_path)
        vector_store.add_chunks(chunks, embeddings)
        vector_store.save()
        
        st.session_state.vector_store = vector_store
        progress_bar.progress(1.0)
        status_text.text(f"Indexed {len(chunks)} chunks successfully!")
        
        return True, f"Successfully indexed {len(chunks)} chunks from {len(set(c.file_path for c in chunks))} files."
    
    except Exception as e:
        return False, f"Error indexing repository: {str(e)}"


# Sidebar
with st.sidebar:
    st.title("🤖 AI Codebase Chat")
    st.markdown("---")
    
    # API Key status
    groq_key = os.getenv("GROQ_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY")

    if groq_key:
        st.success("✅ Groq API configured (Priority)")
        st.session_state.llm_provider = get_llm_provider()
    elif gemini_key:
        st.success("✅ Gemini API configured (Fallback)")
        st.session_state.llm_provider = get_llm_provider()
    else:
        st.error("❌ No API key found")
        st.warning("Please set GROQ_API_KEY or GEMINI_API_KEY environment variable")
        st.session_state.llm_provider = None
    st.markdown("---")
    
    # Repository input
    st.subheader("Repository Input")
    repo_url = st.text_input("GitHub Repository URL", placeholder="https://github.com/user/repo")
    
    # ZIP upload
    uploaded_file = st.file_uploader("Or upload ZIP file", type=['zip'])
    
    # Index button
    if st.button("📥 Index Repo", type="primary", use_container_width=True):
        if repo_url or uploaded_file:
            with st.spinner("Loading repository..."):
                if repo_url:
                    if is_valid_github_url(repo_url):
                        repo_path = load_repository(repo_url=repo_url)
                    else:
                        st.error("Invalid GitHub URL")
                        repo_path = None
                else:
                    repo_path = load_repository(zip_file=uploaded_file.read())
                
                if repo_path and repo_path.exists():
                    st.session_state.repo_path = repo_path
                    st.success(f"Repository loaded: {repo_path.name}")
                    
                    # Index repository
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    success, message = index_repository(repo_path, progress_bar, status_text)
                    
                    if success:
                        st.session_state.indexed = True
                        st.success(message)
                    else:
                        st.error(message)
                        st.session_state.indexed = False
                else:
                    st.error("Failed to load repository")
        else:
            st.warning("Please provide a GitHub URL or upload a ZIP file")
    
    # Clear index button
    if st.button("🗑️ Clear Index", use_container_width=True):
        st.session_state.indexed = False
        st.session_state.vector_store = None
        st.session_state.repo_path = None
        st.session_state.chat_history = []
        st.success("Index cleared")
    
    st.markdown("---")
    
    # Index status
    if st.session_state.indexed and st.session_state.vector_store:
        stats = st.session_state.vector_store.get_stats()
        st.info(f"📊 Indexed: {stats['total_chunks']} chunks")


# Main area - Tabs
tab1, tab2, tab3 = st.tabs(["💬 Chat with Repo", "🐛 Debugger", "📋 Repo Summary"])

# Tab 1: Chat
with tab1:
    st.header("Chat with Repository")
    
    if not st.session_state.indexed or st.session_state.vector_store is None:
        st.warning("Please index a repository first using the sidebar.")
    elif st.session_state.llm_provider is None:
        st.error("LLM API key not configured. Please set GROQ_API_KEY or GEMINI_API_KEY environment variable.")
    else:
        # Initialize RAG chat
        if st.session_state.embedding_model is None:
            st.session_state.embedding_model = EmbeddingModel()
        
        rag_chat = RAGChat(
            vector_store=st.session_state.vector_store,
            embedding_model=st.session_state.embedding_model,
            llm_provider=st.session_state.llm_provider
        )
        
        # Display chat history
        for i, (role, message, citations) in enumerate(st.session_state.chat_history):
            with st.chat_message(role):
                st.markdown(message)
                if citations:
                    with st.expander("📎 References"):
                        for cit in citations:
                            st.text(f"File: {cit['file_path']}")
                            st.caption(f"Chunk: {cit['chunk_id']} | Lines: {cit['start_line']}-{cit['end_line']}")
        
        # Chat input
        user_question = st.chat_input("Ask a question about the codebase...")
        
        if user_question:
            # Add user message to history
            st.session_state.chat_history.append(("user", user_question, []))
            
            # Display user message
            with st.chat_message("user"):
                st.markdown(user_question)
            
            # Get response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    answer, citations = rag_chat.query(user_question, top_k=5)
                    st.markdown(answer)
                    
                    if citations:
                        with st.expander("📎 References"):
                            for cit in citations:
                                st.text(f"File: {cit['file_path']}")
                                st.caption(f"Chunk: {cit['chunk_id']} | Lines: {cit['start_line']}-{cit['end_line']}")
            
            # Add assistant response to history
            st.session_state.chat_history.append(("assistant", answer, citations))
            
            st.rerun()

# Tab 2: Debugger
with tab2:
    st.header("Debugger Mode")
    
    if not st.session_state.indexed or st.session_state.vector_store is None:
        st.warning("Please index a repository first using the sidebar.")
    elif st.session_state.llm_provider is None:
        st.error("LLM API key not configured. Please set GROQ_API_KEY or GEMINI_API_KEY environment variable.")
    else:
        # Initialize debugger
        if st.session_state.embedding_model is None:
            st.session_state.embedding_model = EmbeddingModel()
        
        debugger = Debugger(
            vector_store=st.session_state.vector_store,
            embedding_model=st.session_state.embedding_model,
            llm_provider=st.session_state.llm_provider
        )
        
        error_trace = st.text_area(
            "Paste error message or stack trace:",
            height=200,
            placeholder="Traceback (most recent call last):\n  File \"example.py\", line 10, in <module>\n    ..."
        )
        
        if st.button("🔍 Analyze Error", type="primary"):
            if error_trace.strip():
                with st.spinner("Analyzing error..."):
                    analysis, patch, citations = debugger.analyze_error(error_trace, top_k=10)
                
                st.subheader("Analysis")
                st.markdown(analysis)
                
                if patch:
                    st.subheader("Suggested Fix (Patch)")
                    st.code(patch, language="diff")
                
                if citations:
                    st.subheader("📎 Relevant Code References")
                    for cit in citations:
                        with st.expander(f"{cit['file_path']} (Lines {cit['start_line']}-{cit['end_line']})"):
                            st.caption(f"Chunk ID: {cit['chunk_id']} | Language: {cit['language']}")
            else:
                st.warning("Please paste an error message or stack trace.")

# Tab 3: Repo Summary
with tab3:
    st.header("Repository Summary")
    
    if not st.session_state.repo_path:
        st.warning("Please load a repository first using the sidebar.")
    else:
        repo_path = st.session_state.repo_path
        
        # Basic info
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Repository", repo_path.name)
        with col2:
            code_files = filter_code_files(repo_path)
            st.metric("Code Files", len(code_files))
        with col3:
            entry_points = detect_entry_points(repo_path)
            st.metric("Entry Points", len(entry_points))
        
        st.markdown("---")
        
        # Entry points
        if entry_points:
            st.subheader("Entry Points")
            for ep in entry_points:
                st.code(str(ep.relative_to(repo_path)), language="text")
        
        # Dependencies
        dependencies = read_dependencies(repo_path)
        st.subheader("Dependencies")
        
        if dependencies['python']:
            st.write("**Python:**")
            st.code("\n".join(dependencies['python'][:20]), language="text")
        
        if dependencies['node']:
            st.write("**Node.js:**")
            st.code("\n".join(dependencies['node'][:20]), language="text")
        
        if dependencies['java']:
            st.write("**Java:**")
            st.code("\n".join(dependencies['java']), language="text")
        
        # LLM-generated summary
        if st.session_state.llm_provider:
            st.markdown("---")
            st.subheader("AI-Generated Summary")
            
            if st.button("Generate Summary"):
                with st.spinner("Generating summary..."):
                    summary = get_repo_summary(repo_path, st.session_state.vector_store, st.session_state.llm_provider)
                    st.markdown(summary)
        else:
            st.info("Configure an API key to generate AI-powered summary.")