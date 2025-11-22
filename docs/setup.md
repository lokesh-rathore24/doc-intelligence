## Setup Instructions

### Prerequisites

- Python 3.8 or higher
- OpenAI API key

### Installation

1. **Clone the repository** (if not already done)

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set environment variables:**
   Create a `.env` file in the project root:
   ```bash
   OPENAI_API_KEY=your_openai_api_key_here
   ```

   Or export it:
   ```bash
   export OPENAI_API_KEY=your_openai_api_key_here
   ```

4. **Run the application:**
   ```bash
   python -m app.main
   ```

   Or using uvicorn directly:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```

5. **Access the API:**
   - API Documentation: http://localhost:8000/docs
   - Health Check: http://localhost:8000/health

### First Run

On first startup, the application will:
1. Initialize the SQLite database (`rag_pipeline.db`)
2. Process all PDF files in the `sample_data/` folder
3. Extract text, chunk, generate embeddings, and store in database
4. This may take a few minutes depending on the number and size of PDFs

Subsequent runs will skip already processed documents.


## Testing

Run tests with:
```bash
pytest tests/
```
