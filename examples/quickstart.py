"""Minimal synchronous quickstart for doc-intelligence.

Run:
    export OPENAI_API_KEY="your-key"
    python examples/quickstart.py
"""

from doc_intelligence import DocIntelligence, configure_logging, get_logger

configure_logging(level="INFO")
logger = get_logger(__name__)


def main() -> None:
    with DocIntelligence(database_url="sqlite+aiosqlite:///./data/quickstart.db") as di:
        kb = di.create_knowledge_base(
            "Platform Docs",
            description="Architecture and operations guides",
            system_prompt="Answer concisely and cite the exact source document.",
        )

        di.upload_document(kb.id, "./sample_data/01_platform_overview.md")
        di.upload_document(kb.id, "./sample_data/03_employee_handbook.pdf")

        hits = di.search(kb.id, "Enterprise SLA monthly uptime", limit=3)
        for hit in hits.results:
            logger.info(
                "Hit score=%.2f source=%s",
                hit.similarity_score,
                hit.metadata.get("document_filename"),
            )

        reply = di.chat(kb.id, "What uptime does the Enterprise SLA guarantee?")
        print("\nAnswer:\n", reply.message.content)
        print(
            "\nSources:",
            [f"{s.document_filename} (chunk {s.chunk_index})" for s in reply.sources],
        )


if __name__ == "__main__":
    main()
