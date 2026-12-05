# code_analyzer
# Code Analyzer

Upload a repository and ask questions about its code. The app scans supported source
files, chunks code by language structures (such as functions, classes, and Markdown
sections), indexes the chunks with TF-IDF, and retrieves relevant context for answers.

If a Tree-sitter grammar is unavailable, the chunker falls back to overlapping
line-based chunks.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
```

### 2. Navigate to the project directory

```bash
cd YOUR-REPOSITORY
```

### 3. Create a virtual environment (recommended)

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure environment variables

Create a `.env` file in the project root directory:

```env
GEMINI_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
```

Replace the placeholder values with your actual API keys.

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

The upload pipeline uses `src/chunking` for structural chunking. Its configured
fallback chunk size and overlap are controlled by the existing `chunk_size` and
`overlap` parameters; structural chunk sizes use `ChunkConfig` token limits.

**Note:** Never share or upload your actual `.env` file or API keys to GitHub.
