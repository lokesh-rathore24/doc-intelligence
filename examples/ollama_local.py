"""Run doc-intelligence 100% locally using Ollama (no OpenAI/Gemini API key needed).

Prerequisites:
    ollama pull llama3.2
    ollama pull nomic-embed-text
    ollama serve

Run:
    python examples/ollama_local.py
"""

from doc_intelligence import DocIntelligence, DocIntelligenceConfig


def main() -> None:
    config = DocIntelligenceConfig(
        database_url="sqlite+aiosqlite:///./data/ollama_demo.db",
        openai_api_key="ollama",
        openai_base_url="http://localhost:11434/v1",
        default_llm_provider="openai",
        default_llm_model="llama3.2",
        default_embedding_provider="openai",
        default_embedding_model="nomic-embed-text",
    )

    with DocIntelligence(config) as di:
        kb = di.create_knowledge_base("Local Docs")
        di.upload_document(kb.id, "./sample_data/01_platform_overview.md")

        reply = di.chat(kb.id, "Summarize the rate limits and token TTL.")
        print("Answer:\n", reply.message.content)


if __name__ == "__main__":
    main()
