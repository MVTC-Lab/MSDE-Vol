"""Portable bindings for registered assets, roles and release states."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def checked(entry, root=ROOT):
    root = Path(root).resolve()
    path = (root / entry["path"]).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("release asset missing/outside root: " + entry["path"])
    if digest(path) != entry["sha256"]:
        raise ValueError("release asset checksum differs: " + entry["path"])
    return path


def load_support(root=ROOT):
    root = Path(root).resolve()
    index = read(root / "configs/release.json")
    from tools.support import read_support

    plan = read_support(checked(index["support"], root), index["support"])
    # Absolute paths are created in memory for the unmodified production loader.
    # Published configuration files contain only release-relative references.
    for h in index["horizons"]:
        for entry in plan["horizons"][h]["sources"]:
            path = (root / entry["path"]).resolve()
            if not path.is_relative_to(root):
                raise ValueError("source outside release")
            entry["path"] = str(path)
    return plan


def query_metadata(horizon, role="VAL", *, root=ROOT):
    """Original declared query keys only; no numeric inputs/targets/forward."""
    plan = load_support(root)
    if horizon not in plan["horizons"] or role not in ("TRAIN", "VAL", "TEST"):
        raise ValueError("original horizon and role required")
    keys = sorted(
        {
            (a, int(i))
            for co in plan["horizons"][horizon]["cohorts"]
            for a, ix in co[role + "_indices"].items()
            for i in ix
        }
    )
    return [dict(asset=a, row_index=i) for a, i in keys]


class LazyBundle:
    def __init__(self, plan, horizon, owner, assets):
        self._plan, self._horizon, self._owner = plan, horizon, owner
        self._assets = tuple(assets)
        self._loaded = None

    @property
    def is_loaded(self):
        return self._loaded is not None

    def _get(self):
        if self._loaded is None:
            from internal.scripts.fixed65_models import load_bundle

            self._loaded = load_bundle(
                self._plan, self._horizon, self._owner, asset_subset=list(self._assets)
            )
        return self._loaded

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._get(), name)
