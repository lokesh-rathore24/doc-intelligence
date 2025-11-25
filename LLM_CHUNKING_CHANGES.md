# LLM-Based Chunking Implementation

## Overview

The chunking service has been updated to use OpenAI's LLM for intelligent document chunking instead of custom rule-based logic. This provides more semantic and context-aware chunking that better preserves meaning and document structure.

## Changes Made

### 1. Modified Files

#### `app/services/chunking_service.py`
- **Added OpenAI Integration**: Now uses OpenAI's API for intelligent chunking
- **New Parameters**: Added `llm_model` and `api_key` parameters to the `ChunkingService` constructor
- **LLM-Based Chunking Method**: Added `_chunk_with_llm()` method that:
  - Sends the document and chunking parameters to OpenAI LLM
  - Receives intelligently chunked text as JSON response
  - Handles parsing and validation of LLM output
  - Includes retry logic for robustness
- **Fallback Mechanism**: Added `_fallback_chunk()` method for simple sentence-based chunking if LLM fails
- **Simplified Methods**: Updated `chunk_text()`, `chunk_markdown_text()`, and `chunk_document()` to use LLM chunking
- **Removed Old Logic**: Removed 300+ lines of complex custom chunking logic that manually handled:
  - Paragraph splitting
  - Sentence splitting
  - Manual overlap management
  - Post-processing and merging
  - Markdown section splitting

#### `app/prompts.py`
- **Added CHUNKING_PROMPT**: New prompt template that instructs the LLM on how to chunk documents:
  - Preserve semantic boundaries
  - Maintain context in each chunk
  - Respect size constraints (chunk_size, min_chunk_size, chunk_overlap)
  - Handle markdown structure appropriately
  - Return chunks as a JSON array

#### `tests/test_rag_pipeline.py`
- **Updated Test Fixture**: Modified `chunking_service` fixture to:
  - Check for OPENAI_API_KEY environment variable
  - Skip tests if API key is not available
  - Pass API key to ChunkingService constructor

### 2. New Files

#### `test_llm_chunking.py`
- Demonstration script showing LLM-based chunking in action
- Tests chunking with a sample markdown document
- Shows chunking statistics and results
- Can be run standalone to verify the implementation

## Benefits of LLM-Based Chunking

### 1. **Semantic Awareness**
- LLM understands the content and splits at meaningful boundaries
- Preserves topic coherence within chunks
- Better context preservation for RAG retrieval

### 2. **Structure Preservation**
- Automatically detects and preserves markdown structure
- Keeps headers with their content
- Doesn't break code blocks or lists

### 3. **Flexibility**
- Adapts to different document types automatically
- Understands domain-specific content
- No need for complex rule-based logic

### 4. **Maintainability**
- Reduced code complexity (removed 300+ lines of custom logic)
- Easier to understand and maintain
- Less prone to edge case bugs

## How It Works

### High-Level Flow

1. **Input**: Document text + chunking parameters (chunk_size, overlap, min_size)
2. **LLM Request**: Send text and parameters to OpenAI with chunking instructions
3. **LLM Processing**: LLM analyzes content and creates intelligent chunks
4. **Response Parsing**: Parse JSON array of chunks from LLM response
5. **Validation**: Ensure chunks meet size requirements
6. **Fallback**: If LLM fails, use simple sentence-based chunking
7. **Output**: List of intelligently chunked text segments

### LLM Prompt Strategy

The prompt instructs the LLM to:
- Split at natural boundaries (sections, topics, paragraphs)
- Keep each chunk self-contained and understandable
- Respect target chunk size (with 20% flexibility for semantic meaning)
- Create overlaps at natural boundaries (sentences, paragraphs)
- Preserve markdown formatting
- Return pure JSON array output

### Error Handling

- **Retry Logic**: Up to 3 attempts if LLM call fails
- **JSON Parsing**: Handles various JSON response formats
- **Fallback Mechanism**: Simple chunking if LLM completely fails
- **Validation**: Ensures chunks are valid strings and non-empty

## Usage

### Basic Usage

```python
from app.services.chunking_service import ChunkingService

# Initialize with default parameters
chunking_service = ChunkingService()

# Chunk some text
text = "Your document text here..."
chunks = chunking_service.chunk_text(text)

# Chunk markdown specifically (though LLM handles both)
markdown_text = "# Heading\n\nContent..."
chunks = chunking_service.chunk_markdown_text(markdown_text)

# Chunk with metadata
chunks_with_metadata = chunking_service.chunk_document(
    text,
    metadata={"source": "my_doc.md"}
)
```

### Custom Parameters

```python
# Custom chunk sizes and LLM model
chunking_service = ChunkingService(
    chunk_size=1000,
    chunk_overlap=200,
    min_chunk_size=100,
    llm_model="gpt-4",  # or "gpt-3.5-turbo"
    api_key="your-api-key"  # optional, uses env var by default
)
```

## Requirements

### Environment Variables

```bash
# Required
OPENAI_API_KEY=your-openai-api-key-here
```

### Dependencies

Already included in `requirements.txt`:
- `openai>=1.0.0` - OpenAI Python client

## Testing

### Run the Demo Script

```bash
# Make sure OPENAI_API_KEY is set
export OPENAI_API_KEY=your-key-here

# Run the demonstration
python test_llm_chunking.py
```

### Run Existing Tests

```bash
# Run all tests (requires OPENAI_API_KEY)
pytest tests/test_rag_pipeline.py

# Run specific chunking tests
pytest tests/test_rag_pipeline.py::test_chunking_basic
pytest tests/test_rag_pipeline.py::test_chunking_empty
```

## Performance Considerations

### Pros
- Better chunk quality leads to better RAG retrieval
- More semantic coherence in chunks
- Less edge case handling needed

### Cons
- Requires API call for each document (adds latency)
- Costs associated with OpenAI API usage
- Requires internet connectivity

### Optimization Tips

1. **Batch Processing**: Process multiple documents in parallel
2. **Caching**: Cache chunking results for documents that don't change
3. **Model Selection**: Use `gpt-3.5-turbo` for faster/cheaper chunking
4. **Fallback First**: For very simple documents, could skip LLM and use fallback directly

## Migration Notes

### Backward Compatibility

- **API Compatible**: No changes to public method signatures (except optional new parameters)
- **Existing Code**: All existing code continues to work without modifications
- **Test Updates**: Tests now require OPENAI_API_KEY to be set

### What Changed

| Before | After |
|--------|-------|
| Complex rule-based chunking | LLM-based intelligent chunking |
| 400+ lines of custom logic | ~100 lines + LLM call |
| Manual markdown detection | LLM automatically handles markdown |
| Fixed boundary detection | Semantic boundary detection |
| No external dependencies (for chunking) | Requires OpenAI API |

## Future Enhancements

Potential improvements for the future:

1. **Hybrid Approach**: Use LLM for complex documents, fallback for simple ones
2. **Chunk Quality Scoring**: Validate chunk quality and retry if needed
3. **Custom Instructions**: Allow document-specific chunking instructions
4. **Local LLM Support**: Add support for local LLMs (e.g., Ollama) to reduce costs
5. **Caching Layer**: Cache chunks for unchanged documents

## Conclusion

The LLM-based chunking implementation provides significantly better document chunking quality by leveraging the semantic understanding capabilities of large language models. This leads to improved RAG retrieval and better responses to user queries.

The implementation maintains backward compatibility while providing a path forward for more intelligent document processing.
