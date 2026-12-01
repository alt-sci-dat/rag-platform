"""Back up and restore Chroma collections as portable, compressed JSONL.

    python scripts/chroma_backup.py export --out backups/chroma-2026-12-01.jsonl.gz
    python scripts/chroma_backup.py restore --in backups/chroma-2026-12-01.jsonl.gz [--replace]
    python scripts/chroma_backup.py verify --in backups/chroma-2026-12-01.jsonl.gz

Works against a Chroma server (CHROMA_HOST / CHROMA_PORT, or --host / --port) or
an embedded on-disk store (--path, else CHROMA_DIR / CHROMA_PATH). The file holds
ids, documents, metadata and the stored embeddings, so a restore does not need the
embedding model and does not re-embed anything. Because it goes through the Chroma
API rather than copying files, a backup taken from one Chroma version restores into
another, and it can run while the server is serving traffic (each collection is read
in pages; writes that land during the export may or may not be included).

Only depends on chromadb, so the same script runs inside the API image, in a
Kubernetes CronJob, or from a laptop.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from collections.abc import Iterator

FORMAT = "chroma-jsonl"
FORMAT_VERSION = 1
PAGE = 500


def connect(args):
    import chromadb
    from chromadb.config import Settings

    settings = Settings(anonymized_telemetry=False)
    host = args.host or os.getenv("CHROMA_HOST")
    if host:
        port = int(args.port or os.getenv("CHROMA_PORT", "8000"))
        headers = None
        token = os.getenv("CHROMA_AUTH_TOKEN")
        if token:
            headers = {"Authorization": f"Bearer {token}"}
        ssl = os.getenv("CHROMA_SSL", "").lower() in {"1", "true", "yes", "on"}
        return chromadb.HttpClient(host=host, port=port, ssl=ssl, headers=headers, settings=settings)
    path = args.path or os.getenv("CHROMA_DIR") or os.getenv("CHROMA_PATH")
    if not path:
        sys.exit("Set --host/CHROMA_HOST for a server or --path/CHROMA_DIR for an on-disk store")
    return chromadb.PersistentClient(path=path, settings=settings)


def collection_names(client) -> list[str]:
    # chromadb < 0.6 returns Collection objects, later versions return names.
    return sorted(c if isinstance(c, str) else c.name for c in client.list_collections())


def _plain(value):
    """Embeddings come back as numpy arrays in newer chromadb; JSON needs lists."""
    if value is None:
        return None
    tolist = getattr(value, "tolist", None)
    return tolist() if tolist else list(value)


def _user_metadata(metadata: dict | None) -> dict | None:
    return dict(metadata) if metadata else None


def export(client, out_path: str, only: list[str] | None) -> dict[str, int]:
    names = only or collection_names(client)
    counts: dict[str, int] = {}
    tmp_path = out_path + ".partial"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with gzip.open(tmp_path, "wt", encoding="utf-8") as fh:
        fh.write(json.dumps({"format": FORMAT, "version": FORMAT_VERSION,
                             "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
        for name in names:
            col = client.get_collection(name)
            fh.write(json.dumps({"collection": name, "metadata": _user_metadata(col.metadata)}) + "\n")
            n = 0
            offset = 0
            while True:
                page = col.get(include=["embeddings", "documents", "metadatas"],
                               limit=PAGE, offset=offset)
                ids = page["ids"]
                if not ids:
                    break
                embeddings = page.get("embeddings")
                for i, id_ in enumerate(ids):
                    fh.write(json.dumps({
                        "id": id_,
                        "embedding": _plain(embeddings[i]) if embeddings is not None else None,
                        "document": page["documents"][i] if page.get("documents") else None,
                        "metadata": page["metadatas"][i] if page.get("metadatas") else None,
                    }) + "\n")
                n += len(ids)
                offset += len(ids)
            counts[name] = n
        fh.write(json.dumps({"end": True, "counts": counts}) + "\n")
    # Only a complete file gets the final name, so a crashed run never looks like a backup.
    os.replace(tmp_path, out_path)
    return counts


def _records(in_path: str) -> Iterator[dict]:
    with gzip.open(in_path, "rt", encoding="utf-8") as fh:
        header = json.loads(fh.readline())
        if header.get("format") != FORMAT or header.get("version") != FORMAT_VERSION:
            raise SystemExit(f"{in_path} is not a {FORMAT} v{FORMAT_VERSION} backup")
        for line in fh:
            yield json.loads(line)


def verify(in_path: str) -> dict[str, int]:
    """Reads the whole file and checks the footer counts match the rows."""
    seen: dict[str, int] = {}
    current = None
    footer = None
    for rec in _records(in_path):
        if "collection" in rec:
            current = rec["collection"]
            seen[current] = 0
        elif "end" in rec:
            footer = rec["counts"]
        else:
            seen[current] += 1
    if footer is None:
        raise SystemExit(f"{in_path} is truncated (no footer)")
    if footer != seen:
        raise SystemExit(f"{in_path} footer {footer} does not match rows {seen}")
    return seen


def restore(client, in_path: str, replace: bool) -> dict[str, int]:
    verify(in_path)
    counts: dict[str, int] = {}
    col = None
    batch: list[dict] = []

    def flush():
        if batch:
            fields = {}
            for key, arg in (("embedding", "embeddings"), ("document", "documents"),
                             ("metadata", "metadatas")):
                values = [r[key] for r in batch]
                # Chroma rejects None entries; a field nobody set is simply left out.
                if any(v is not None for v in values):
                    fields[arg] = values
            col.upsert(ids=[r["id"] for r in batch], **fields)
            batch.clear()

    for rec in _records(in_path):
        if "collection" in rec:
            flush()
            name = rec["collection"]
            if replace and name in collection_names(client):
                client.delete_collection(name)
            col = client.get_or_create_collection(name, metadata=rec.get("metadata") or None)
            counts[name] = 0
        elif "end" in rec:
            flush()
        else:
            batch.append(rec)
            counts[col.name] += 1
            if len(batch) >= PAGE:
                flush()
    flush()
    return counts


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("export", "restore", "verify"):
        sp = sub.add_parser(name)
        if name == "export":
            sp.add_argument("--out", required=True, help="output .jsonl.gz file")
            sp.add_argument("--collection", action="append", help="only this collection (repeatable)")
        else:
            sp.add_argument("--in", dest="in_path", required=True, help="backup .jsonl.gz file")
        if name == "restore":
            sp.add_argument("--replace", action="store_true",
                            help="delete each collection before restoring it (default: upsert)")
        if name != "verify":
            sp.add_argument("--host")
            sp.add_argument("--port")
            sp.add_argument("--path")
    args = p.parse_args(argv)

    if args.cmd == "verify":
        counts = verify(args.in_path)
    elif args.cmd == "export":
        counts = export(connect(args), args.out, args.collection)
    else:
        counts = restore(connect(args), args.in_path, args.replace)
    print(json.dumps({"command": args.cmd, "counts": counts}))


if __name__ == "__main__":
    main()
