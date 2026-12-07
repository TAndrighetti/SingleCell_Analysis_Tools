"""
sctools.provenance
==================
Record which state of sctools produced each analysis step.

sctools is installed in editable mode (``pip install -e``), so the version
number alone does not identify the code. This module stores the git commit
of the sctools repository, a flag for uncommitted changes and the Python
environment in the AnnData before it is saved.

Typical usage order
-------------------
1. :func:`GetSctoolsProvenance` – collect the provenance record (dict)
2. One of:

   - :func:`SetCurrentProvenance` – store only the current record in
     ``adata.uns["sctools_provenance"]`` (replaces any older one)
   - :func:`SetProvenance`        – keep one record per step in
     ``adata.uns["provenance"][step]``

Quick start
-----------
>>> from sctools.provenance import SetCurrentProvenance
>>> SetCurrentProvenance(adata)
>>> adata.write_h5ad("05.annotated.h5ad")

Notes
-----
- ``sctools_git_dirty`` only checks files inside the ``sctools/`` package
  folder (tracked changes and new untracked files). Changes in tutorials or
  ``pyproject.toml`` are not counted.
- Git reads the files on disk at call time. It does not see the code that the
  kernel imported earlier (see :func:`SetProvenance`).
"""

from __future__ import annotations

import logging
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from anndata import AnnData

logger = logging.getLogger(__name__)

__all__ = [
    "GetSctoolsProvenance",
    "SetCurrentProvenance",
    "SetProvenance",
]

# Written instead of None, because h5ad cannot store None
_UNAVAILABLE = "unavailable"


def _RunGit(args: list[str], cwd: Path) -> str | None:
    """Run a git command in ``cwd``. Return stdout, or None if git fails."""
    try:
        out = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        # git not installed, not a git repository, or timeout
        return None
    return out.stdout.strip()


def _GetEnvironment() -> tuple[str, str]:
    """Return (type, name) of the running Python environment."""
    prefix = Path(sys.prefix)
    # conda envs (and the conda base) have a conda-meta folder
    if (prefix / "conda-meta").is_dir():
        return "conda", prefix.name
    # venv / virtualenv: prefix differs from the base interpreter
    if sys.prefix != sys.base_prefix:
        return "virtualenv", prefix.name
    return "system", prefix.name


def GetSctoolsProvenance() -> dict:
    """
    Collect the provenance of the sctools code and the Python environment.

    The git repository is found from the location of the imported sctools
    package, so no path is hardcoded. If a value cannot be found (e.g. sctools
    is not inside a git repository), it is set to ``"unavailable"``.

    Returns
    -------
    dict
        Keys: ``sctools_version``, ``sctools_git_commit``, ``sctools_git_dirty``
        (bool, or ``"unavailable"``), ``timestamp_utc`` (ISO 8601),
        ``python_version``, ``environment_type`` (conda / virtualenv / system),
        ``environment_name``, ``python_executable``.

    Examples
    --------
    >>> GetSctoolsProvenance()["sctools_git_commit"]
    '692c26c...'
    """
    package_dir = Path(__file__).resolve().parent

    try:
        sctools_version = version("sctools")
    except PackageNotFoundError:
        sctools_version = _UNAVAILABLE

    commit = _RunGit(["rev-parse", "HEAD"], cwd=package_dir)
    if commit is None:
        dirty = _UNAVAILABLE
    else:
        # "." = the package folder only; ignored files (__pycache__) are not listed
        status = _RunGit(["status", "--porcelain", "--", "."], cwd=package_dir)
        dirty = _UNAVAILABLE if status is None else bool(status)

    env_type, env_name = _GetEnvironment()

    return {
        "sctools_version": sctools_version,
        "sctools_git_commit": commit or _UNAVAILABLE,
        "sctools_git_dirty": dirty,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "environment_type": env_type,
        "environment_name": env_name,
        "python_executable": sys.executable,
    }


def SetCurrentProvenance(adata: AnnData) -> dict:
    """
    Store the current sctools provenance in ``adata.uns["sctools_provenance"]``.

    Use it in the notebook that made ``adata``, right before saving. Any older
    record in that key (e.g. from the file that was loaded) is replaced, so the
    record always describes the export you are about to write. For a history
    with one record per step, use :func:`SetProvenance`.

    Parameters
    ----------
    adata : AnnData
        Object to annotate (modified in place).

    Returns
    -------
    dict
        The record that was stored (see :func:`GetSctoolsProvenance`).

    Examples
    --------
    >>> SetCurrentProvenance(adata)
    >>> adata.write_h5ad("05.annotated.h5ad")
    """
    record = GetSctoolsProvenance()
    if record["sctools_git_dirty"] is True:
        logger.warning(
            "sctools has uncommitted changes. Commit %s does not fully describe "
            "the code used here.",
            record["sctools_git_commit"][:7],
        )
    adata.uns["sctools_provenance"] = record
    return record


def SetProvenance(adata: AnnData, step: str) -> dict:
    """
    Store the sctools provenance in ``adata.uns["provenance"][step]``.

    Records of other steps are kept. All values are str or bool, so they
    survive ``write_h5ad`` / ``read_h5ad``.

    Call it right before saving the result of a step. Git reads the files on
    disk at that moment: if sctools was edited after the kernel imported it,
    the record may not match the code that actually ran. Restart the kernel
    after editing sctools.

    Parameters
    ----------
    adata : AnnData
        Object to annotate (modified in place).
    step : str
        Name of the analysis step, e.g. ``"02.Integration"``. Cannot contain
        ``"/"`` (h5ad uses it as a group separator).

    Returns
    -------
    dict
        The record that was stored.

    Warns
    -----
    Logs a warning if sctools has uncommitted changes, or if ``step`` already
    has a record (it is overwritten).

    Examples
    --------
    >>> SetProvenance(adata, step="02.Integration")
    >>> adata.uns["provenance"]["02.Integration"]["sctools_git_commit"]
    """
    if not isinstance(step, str) or not step or "/" in step:
        raise ValueError(f"`step` must be a non-empty string without '/'. Got: {step!r}")

    provenance = adata.uns.setdefault("provenance", {})
    if not isinstance(provenance, dict):
        raise TypeError(
            f'adata.uns["provenance"] must be a dict. Got: {type(provenance).__name__}'
        )

    record = GetSctoolsProvenance()

    if record["sctools_git_dirty"] is True:
        logger.warning(
            "sctools has uncommitted changes. Commit %s does not fully describe the "
            "code used in step %r.",
            record["sctools_git_commit"][:7],
            step,
        )
    if step in provenance:
        logger.warning(
            "Overwriting the provenance of step %r (previous record from %s).",
            step,
            provenance[step].get("timestamp_utc", "unknown time"),
        )

    provenance[step] = record
    return record
