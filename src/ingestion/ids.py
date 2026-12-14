
import hashlib
import json

def generate_chunk_id(document):
    metadata = document.metadata

    identity = {
        "source": metadata.get("source", ""),
        "page": metadata.get("page", ""),
        "content": document.page_content
    }

    identity_string = json.dumps(
        identity,
        sort_keys=True
    )

    return hashlib.sha256(
        identity_string.encode("utf-8")
    ).hexdigest()
