from app.observability import trace
import logging
import time
from functools import lru_cache
from pinecone import DenseVectorQuery, Pinecone, ServerlessSpec
from app.config import settings


log = logging.getLogger(__name__)

# Update this if your Pinecone index schema names its dense_vector field differently (e.g., "values" or "vector").
DENSE_FIELD = "embedding"


def _dense_field_spec(info) -> tuple[int | None, str | None]:
    """Extract (dimension, metric) from either a schema-based index or a legacy vector index."""
    schema = getattr(info, "schema", None)
    fields = getattr(schema, "fields", None) if schema is not None else None
    if isinstance(fields, dict):
        field_cfg = fields.get(DENSE_FIELD)
        if field_cfg is not None:
            dim = getattr(field_cfg, "dimension", None)
            metric = getattr(field_cfg, "metric", None)
            if dim is not None or metric is not None:
                return (int(dim) if dim is not None else None, str(metric) if metric is not None else None)
        for cfg in fields.values():
            if getattr(cfg, "type", None) == "dense_vector":
                dim = getattr(cfg, "dimension", None)
                metric = getattr(cfg, "metric", None)
                return (int(dim) if dim is not None else None, str(metric) if metric is not None else None)

    dim = getattr(info, "dimension", None)
    metric = getattr(info, "metric", None)
    return (int(dim) if dim is not None else None, str(metric) if metric is not None else None)


def _is_ready(info) -> bool:
    status = getattr(info, "status", None)
    if isinstance(status, dict):
        return bool(status.get("ready"))
    return bool(getattr(status, "ready", False))


@lru_cache(maxsize=1)
def index():
    """Return an initialized Pinecone index. Safe for repeated requests in one process."""
    s = settings()
    if not s.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is missing from .env")
    if not s.pinecone_index_name:
        raise RuntimeError("PINECONE_INDEX_NAME is missing from .env")

    pc = Pinecone(api_key=s.pinecone_api_key)
    name = s.pinecone_index_name

    # Describe rather than list: avoids listing every index and works for existing indexes.
    try:
        info = pc.describe_index(name)
    except Exception as exc:
        # Only create on an actual 404; never hide auth/network failures.
        if getattr(exc, "status", None) != 404:
            raise
        log.info("Creating Pinecone index %s (dimension=%d, metric=cosine)", name, s.embed_dim)
        try:
            pc.create_index(
                name=name,
                dimension=s.embed_dim,
                metric="cosine",
                spec=ServerlessSpec(cloud=s.pinecone_cloud.lower(), region=s.pinecone_region),
            )
        except Exception as create_exc:
            # Another process may have created the index concurrently.
            if getattr(create_exc, "status", None) != 409:
                raise
        info = pc.describe_index(name)

    dim, metric = _dense_field_spec(info)
    if dim is not None and dim != s.embed_dim:
        raise ValueError(
            f"Pinecone index {name} dimension={dim}, expected {s.embed_dim}. "
            "Use a different index name or matching EMBED_DIM."
        )
    if metric is not None and metric.lower() != "cosine":
        raise ValueError(f"Pinecone index {name} must use cosine metric, got {metric}")

    deadline = time.monotonic() + s.pinecone_ready_timeout
    while not _is_ready(info):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Pinecone index {name} was not ready within {s.pinecone_ready_timeout}s")
        time.sleep(3)
        info = pc.describe_index(name)

    log.info("Pinecone index %s ready", name)

    host = getattr(s, "pinecone_index_host", "") or getattr(info, "host", "")
    if host and host.startswith(("http://", "https://", "atlas-")):
        return pc.Index(host=host)
    return pc.Index(name)


def namespace(tenant):
    return "tenant-" + tenant


@trace("upsert")
def upsert(tenant, records):
    if not records:
        return None
    docs = []
    for r in records:
        doc = {
            "_id": r["id"],
            DENSE_FIELD: r["values"],
            "tenant_id": tenant,
        }
        doc.update(r.get("metadata") or {})
        docs.append(doc)

    return index().documents.upsert(
        namespace=namespace(tenant),
        documents=docs,
    )


@trace("search")
def search(tenant, vector, groups, owner, limit=5):
    acl = {
        "$or": [
            {"allowed_groups": {"$in": list(groups or [])}},
            {"owner_sub": {"$eq": owner}},
        ]
    }
    res = index().documents.search(
        namespace=namespace(tenant),
        top_k=limit,
        score_by=[DenseVectorQuery(field=DENSE_FIELD, values=vector)],
        filter=acl,
        include_fields=["text", "title", "page", "document_id", "allowed_groups", "owner_sub"],
    )
    matches = getattr(res, "matches", None) or []
    results = []
    for m in matches:
        raw = m.to_dict() if hasattr(m, "to_dict") else dict(vars(m))
        meta = {
            k: v
            for k, v in raw.items()
            if k not in ("_id", "id", "_score", "score", DENSE_FIELD)
        }
        results.append({
            "id": getattr(m, "id", raw.get("_id", "")),
            "score": getattr(m, "score", raw.get("_score", 0.0)),
            "metadata": meta,
        })
    return results

def delete_document(tenant, ids):
    if ids:
        index().documents.delete(
            namespace=namespace(tenant),
            ids=list(ids),
        )