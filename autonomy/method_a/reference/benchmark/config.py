"""Task config loading (no simulator imports, usable offline)."""

import hashlib
import json

import yaml


def load_config(path, overrides=None):
    """Parsed YAML plus overrides; `_hash` = SHA-256 of the canonical (sorted-key) JSON."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for dotted, value in (overrides or {}).items():
        node = cfg
        *parents, leaf = dotted.split(".")
        for p in parents:
            if node.get(p) is None:
                node[p] = {}
            node = node[p]
        node[leaf] = value
    canon = json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str)
    cfg["_hash"] = hashlib.sha256(canon.encode()).hexdigest()
    return cfg
