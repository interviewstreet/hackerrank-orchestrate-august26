#!/usr/bin/env python3
"""Fallback test runner for environments without pytest installed (this
sandbox has no network access to pip-install it). On the actual dev/judge
machine, just run `pytest tests/` as normal -- this script exists only to
sanity-check the test suite here. Supports the small subset of pytest
fixtures our tests use: tmp_path and monkeypatch.
"""
from __future__ import annotations

import importlib.util
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent


class _MonkeyPatch:
    def __init__(self):
        self._undo = []

    def setattr(self, obj, name, value):
        old = getattr(obj, name)
        self._undo.append((obj, name, old))
        setattr(obj, name, value)

    def undo(self):
        for obj, name, old in reversed(self._undo):
            setattr(obj, name, old)


def _load_module(path: Path):
    rel = path.relative_to(TESTS_DIR.parent)
    mod_name = "_".join(rel.with_suffix("").parts)
    spec = importlib.util.spec_from_file_location(mod_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run():
    test_files = sorted(TESTS_DIR.rglob("test_*.py"))
    total = 0
    failed = []

    for path in test_files:
        module = _load_module(path)
        for name in dir(module):
            if not name.startswith("test_"):
                continue
            func = getattr(module, name)
            if not callable(func):
                continue
            total += 1
            kwargs = {}
            tmp_dir = None
            mp = None
            arg_names = func.__code__.co_varnames[: func.__code__.co_argcount]
            if "tmp_path" in arg_names:
                tmp_dir = tempfile.mkdtemp()
                kwargs["tmp_path"] = Path(tmp_dir)
            if "monkeypatch" in arg_names:
                mp = _MonkeyPatch()
                kwargs["monkeypatch"] = mp
            try:
                func(**kwargs)
                print(f"PASS  {path.relative_to(TESTS_DIR.parent)}::{name}")
            except Exception:
                failed.append((path, name))
                print(f"FAIL  {path.relative_to(TESTS_DIR.parent)}::{name}")
                traceback.print_exc()
            finally:
                if mp is not None:
                    mp.undo()
                if tmp_dir is not None:
                    shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"\n{total - len(failed)}/{total} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(run())
