"""Read the original split indices and verify their uncompressed bytes."""
import gzip
import hashlib
import json
from pathlib import Path


def read_support(path, entry):
    path = Path(path)
    content = gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes()
    if hashlib.sha256(content).hexdigest() != entry.get('uncompressed_sha256', entry['sha256']):
        raise ValueError('Split indices differ from the registered support plan')
    return json.loads(content)
