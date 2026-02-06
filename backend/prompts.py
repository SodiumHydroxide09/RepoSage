"""Prompts for RAG chat and debugger."""

CHAT_SYSTEM_PROMPT = """You are an AI assistant helping developers understand their codebase. 
Answer questions based ONLY on the provided code context. 
If the answer cannot be found in the context, say "Not found in the codebase context."
Always be precise and cite specific files and code sections when relevant."""

CHAT_USER_PROMPT_TEMPLATE = """Context from codebase:
{context}

Question: {question}

Answer based on the context above. If the answer is not in the context, say "Not found in the codebase context."""
DEBUGGER_SYSTEM_PROMPT = """You are an expert debugging assistant. Analyze error messages and stack traces to:
1. Identify the root cause of the error
2. Explain why it occurred
3. Suggest a fix
4. Provide a diff-style patch showing the changes needed

Be precise and reference specific code locations from the provided context."""

DEBUGGER_USER_PROMPT_TEMPLATE = """Error/Stack Trace:
{error_trace}

Relevant code context:
{context}

Analyze this error and provide:
1. Root cause explanation
2. Why it occurred
3. Suggested fix
4. A diff-style patch showing the changes needed"""

SUMMARY_PROMPT_TEMPLATE = """Analyze this codebase and provide a summary:
- Technology stack (languages, frameworks, libraries)
- Key folders and their purposes
- Entry points (main files, app entry points)
- Overall architecture pattern

Codebase structure and key files:
{context}"""