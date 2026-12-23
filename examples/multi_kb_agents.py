"""Multi-knowledge-base AI Agent example with scoped retrieval and streaming.

Run:
    export OPENAI_API_KEY="your-key"
    python examples/multi_kb_agents.py
"""

import asyncio

from doc_intelligence import AsyncDocIntelligence


async def main() -> None:
    async with AsyncDocIntelligence(
        database_url="sqlite+aiosqlite:///./data/agents_demo.db"
    ) as di:
        eng_kb = await di.create_knowledge_base("Engineering")
        ops_kb = await di.create_knowledge_base("People Ops")

        await di.upload_document(eng_kb.id, "./sample_data/02_incident_runbook.markdown")
        await di.upload_document(ops_kb.id, "./sample_data/03_employee_handbook.pdf")

        advisor = await di.create_agent(
            "Company Advisor",
            system_prompt=(
                "You are an internal advisor. Answer accurately using retrieved "
                "policies and runbooks, citing source filenames."
            ),
            knowledge_base_ids=[eng_kb.id, ops_kb.id],
            temperature=0.2,
        )

        print("Streaming cross-KB response:")
        async for chunk in di.chat_with_agent_stream(
            advisor.id,
            "What is the SEV-1 response target and the home office allowance?",
        ):
            if chunk.delta:
                print(chunk.delta, end="", flush=True)
            if chunk.done:
                print(
                    "\n\nSources:",
                    [s.document_filename for s in (chunk.sources or [])],
                )

        # Optionally restrict a single turn to one attached KB
        scoped = await di.chat_with_agent(
            advisor.id,
            "How many days of vacation carry over?",
            knowledge_base_id=ops_kb.id,
        )
        print("\nScoped reply:\n", scoped.message.content)


if __name__ == "__main__":
    asyncio.run(main())
