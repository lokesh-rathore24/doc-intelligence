"""Command-line interface for Document Intelligence (`doc-intel`)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

from doc_intelligence import DocIntelligence, DocIntelligenceConfig, configure_logging
from doc_intelligence.exceptions import DocIntelligenceError


def _build_parser() -> argparse.ArgumentParser:
    common_sub = argparse.ArgumentParser(add_help=False)
    common_sub.add_argument(
        "--db-url", default=argparse.SUPPRESS, help="Override DATABASE_URL"
    )
    common_sub.add_argument(
        "--log-level", default=argparse.SUPPRESS, help="Log level"
    )

    parser = argparse.ArgumentParser(
        prog="doc-intel",
        description="Document Intelligence SDK CLI for ingesting, searching, and querying knowledge bases.",
    )
    parser.add_argument("--db-url", default=None, help="Override DATABASE_URL")
    parser.add_argument("--log-level", default="WARNING", help="Log level")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser(
        "ingest", parents=[common_sub], help="Ingest a file or directory into a KB"
    )
    p_ingest.add_argument("kb_name", help="Knowledge base name (created if missing)")
    p_ingest.add_argument("path", help="File or directory path")
    p_ingest.add_argument("--recursive", action="store_true")

    p_search = sub.add_parser(
        "search", parents=[common_sub], help="Search a knowledge base"
    )
    p_search.add_argument("kb_name", help="Knowledge base name")
    p_search.add_argument("query", help="Search query")
    p_search.add_argument("--limit", type=int, default=5)
    p_search.add_argument("--mode", choices=["vector", "keyword", "hybrid"], default=None)

    p_ask = sub.add_parser(
        "ask", parents=[common_sub], help="Ask a grounded question against a KB"
    )
    p_ask.add_argument("kb_name", help="Knowledge base name")
    p_ask.add_argument("question", help="Question to ask")
    p_ask.add_argument("--mode", choices=["vector", "keyword", "hybrid"], default=None)

    p_reindex = sub.add_parser(
        "reindex", parents=[common_sub], help="Re-index all documents in a KB"
    )
    p_reindex.add_argument("kb_name", help="Knowledge base name")

    p_mig = sub.add_parser(
        "migrate-vectors",
        parents=[common_sub],
        help="Convert legacy pickled embeddings to safe VEC1 format",
    )
    p_mig.add_argument("--kb-name", default=None)

    p_serve = sub.add_parser(
        "serve", parents=[common_sub], help="Run the FastAPI server via uvicorn"
    )
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    configure_logging(level=args.log_level)

    if args.command == "serve":
        try:
            import uvicorn
        except ImportError:
            print(
                "uvicorn is required for `doc-intel serve`. Install `doc-intelligence[server]`.",
                file=sys.stderr,
            )
            return 1

        if args.db_url:
            os.environ["DATABASE_URL"] = args.db_url
        os.environ["LOG_LEVEL"] = str(args.log_level).upper()
        uvicorn.run(
            "app.main:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
            log_level=str(args.log_level).lower(),
        )
        return 0

    overrides = {"database_url": args.db_url} if args.db_url else {}
    try:
        config = DocIntelligenceConfig.from_env(**overrides)
        with DocIntelligence(config) as di:
            if args.command == "ingest":
                target = Path(args.path)
                if not target.exists():
                    print(f"Path not found: {target}", file=sys.stderr)
                    return 1
                kb = di.get_knowledge_base_by_name(
                    args.kb_name
                ) or di.create_knowledge_base(args.kb_name)
                if target.is_dir():
                    docs = di.ingest_directory(kb.id, target, recursive=args.recursive)
                else:
                    docs = [di.upload_document(kb.id, target)]
                print(json.dumps({"kb_id": kb.id, "ingested": len(docs)}, indent=2))
                return 0

            if args.command == "search":
                kb = di.get_knowledge_base_by_name(args.kb_name)
                if kb is None:
                    print(f"Knowledge base '{args.kb_name}' not found", file=sys.stderr)
                    return 1
                res = di.search(
                    kb.id, args.query, limit=args.limit, search_mode=args.mode
                )
                print(res.model_dump_json(indent=2))
                return 0

            if args.command == "ask":
                kb = di.get_knowledge_base_by_name(args.kb_name)
                if kb is None:
                    print(f"Knowledge base '{args.kb_name}' not found", file=sys.stderr)
                    return 1
                reply = di.chat(kb.id, args.question, search_mode=args.mode)
                print(reply.message.content)
                return 0

            if args.command == "reindex":
                kb = di.get_knowledge_base_by_name(args.kb_name)
                if kb is None:
                    print(f"Knowledge base '{args.kb_name}' not found", file=sys.stderr)
                    return 1
                docs = di.reindex_knowledge_base(kb.id)
                print(json.dumps({"kb_id": kb.id, "reindexed": len(docs)}, indent=2))
                return 0

            if args.command == "migrate-vectors":
                kb_id = None
                if args.kb_name:
                    kb = di.get_knowledge_base_by_name(args.kb_name)
                    if kb is None:
                        print(
                            f"Knowledge base '{args.kb_name}' not found",
                            file=sys.stderr,
                        )
                        return 1
                    kb_id = kb.id
                converted = di.migrate_legacy_vectors(kb_id=kb_id)
                print(json.dumps({"converted": converted}, indent=2))
                return 0
    except (DocIntelligenceError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
