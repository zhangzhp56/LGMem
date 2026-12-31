"""Stage a run's files beside their destinations and publish them together."""

from __future__ import annotations

import os
import shutil
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def staged_outputs(*paths, inputs=()):
    """Yield destination -> temporary path, then publish on normal exit only."""
    targets = [Path(p) for p in paths if p is not None]
    resolved = {p.resolve() for p in targets}
    if len(resolved) != len(targets) or any(Path(p).resolve() in resolved for p in inputs if p):
        raise ValueError("Inputs and outputs must have distinct paths")

    with ExitStack() as stack:
        folders = {}
        staged = {}
        for target in targets:
            parent = target.parent
            if target.is_symlink() or (target.exists() and not target.is_file()):
                raise ValueError(f"Expected a regular output file: {target}")
            if parent not in folders:
                parent.mkdir(parents=True, exist_ok=True)
                folders[parent] = Path(stack.enter_context(TemporaryDirectory(dir=parent, prefix=".lgmem-")))
            staged[target] = folders[parent] / target.name
        yield staged
        publish_files(staged)


def publish_files(staged: dict[Path, Path | None]) -> None:
    """Replace generated files, rolling back earlier replacements if a later one fails.

    A None source retires a file from a previous BEAM evaluation.
    """
    with ExitStack() as stack:
        backups = {}
        for dest, source in staged.items():
            if source is not None and not source.is_file():
                raise FileNotFoundError(f"Missing staged output: {source}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.is_symlink() or (dest.exists() and not dest.is_file()):
                raise ValueError(f"Expected a regular output file: {dest}")
            if dest.exists():
                saved = Path(stack.enter_context(TemporaryDirectory(dir=dest.parent))) / dest.name
                try:
                    os.link(dest, saved)
                except OSError:
                    shutil.copy2(dest, saved)
                backups[dest] = saved

        replaced = []
        try:
            for dest, source in staged.items():
                if source is None:
                    dest.unlink(missing_ok=True)
                else:
                    source.replace(dest)
                replaced.append(dest)
        except BaseException:
            for dest in reversed(replaced):
                if dest in backups:
                    backups[dest].replace(dest)
                else:
                    dest.unlink(missing_ok=True)
            raise
