"""Copy every document chunk from Chroma into Postgres + pgvector.

Embeddings are copied as they are, so nothing is re-embedded and answers stay the
same. Safe to run more than once: chunks are upserted. Chunks stored before
tenants existed go to the default tenant.

    python scripts/migrate_to_pgvector.py            # reads CHROMA_* and DATABASE_URL
    python scripts/migrate_to_pgvector.py --dry-run  # counts only

Then set VECTOR_BACKEND=pgvector and restart the API. Keep the Chroma volume until
you have checked the answers; switching back is just VECTOR_BACKEND=chroma.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ragplatform.db import Database  # noqa: E402
from ragplatform.retrieval import ChromaVectorStore, PgVectorStore, copy_store  # noqa: E402

from app.config import settings  # noqa: E402
from app.engine import collection_name_for, make_chroma_client  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database-url", default=settings.vector_database_url
                        or settings.database_url, help="target Postgres (default: env)")
    parser.add_argument("--collection", default=collection_name_for(settings.embed_model))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.database_url and not args.dry_run:
        parser.error("set VECTOR_DATABASE_URL or DATABASE_URL, or pass --database-url")

    client = make_chroma_client()
    src = ChromaVectorStore({args.collection: client.get_collection(args.collection)})
    total = src.count(None, args.collection)
    print(f"Chroma collection {args.collection}: {total} chunks")
    if args.dry_run:
        return 0
    dst = PgVectorStore(Database(args.database_url))
    counts = copy_store(src, dst, args.collection)
    for tenant, n in sorted(counts.items()):
        print(f"  tenant {tenant}: {n} chunks copied")
    copied = dst.count(None, args.collection)
    print(f"pgvector collection {args.collection}: {copied} chunks")
    return 0 if copied >= total else 1


if __name__ == "__main__":
    raise SystemExit(main())
