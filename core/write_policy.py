import difflib
import hashlib
import os
import shutil
import stat
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

WRITE_ROOTS = (Path.home() / "myBud",)
BACKUP_ROOT = Path.home() / ".local/share/myBud/backups"
MAX_EDIT_BYTES = 2_000_000
WRITABLE_SUFFIXES = {".json", ".md", ".py", ".toml", ".txt", ".yaml", ".yml"}
NON_WRITABLE_DIRECTORIES = {".git", ".venv", "__pycache__"}


class WritePolicyError(PermissionError):
    pass


@dataclass(frozen=True)
class TextChangeResult:
    path: str
    changed: bool
    backup_path: str | None
    sha256: str
    diff: str


def _resolve_write_target(path: Path | str) -> tuple[Path, Path, Path]:
    requested = Path(path).expanduser()

    for configured_root in WRITE_ROOTS:
        root = Path(os.path.abspath(configured_root.expanduser()))
        if root.is_symlink() or not root.is_dir():
            continue
        candidate = requested if requested.is_absolute() else root / requested
        candidate = Path(os.path.abspath(candidate))
        try:
            relative = candidate.relative_to(root)
        except ValueError:
            continue
        if not relative.parts:
            raise WritePolicyError("Cannot write to a directory")
        if NON_WRITABLE_DIRECTORIES.intersection(relative.parts[:-1]):
            raise WritePolicyError("Generated and repository-internal directories are not writable")

        current = root
        for part in relative.parts[:-1]:
            current /= part
            if current.is_symlink():
                raise WritePolicyError("Symbolic-link paths are not writable")
            if not current.is_dir():
                raise WritePolicyError("Parent directory must already exist")

        target = current / relative.parts[-1]
        if target.is_symlink():
            raise WritePolicyError("Symbolic-link files are not writable")
        if target.suffix.casefold() not in WRITABLE_SUFFIXES:
            raise WritePolicyError("This file type is outside the write allowlist")
        if target.exists() and not target.is_file():
            raise WritePolicyError("Only regular files can be changed")
        return target, root, relative

    raise WritePolicyError("Path is outside the myBud write allowlist")


def apply_text_change(
    path: Path | str,
    content: str,
    expected_sha256: str | None = None,
) -> TextChangeResult:
    target, root, relative = _resolve_write_target(path)
    new_bytes = content.encode("utf-8")
    if len(new_bytes) > MAX_EDIT_BYTES:
        raise WritePolicyError("Text changes must be 2 MB or smaller")

    existed = target.exists()
    old_bytes = target.read_bytes() if existed else b""
    if len(old_bytes) > MAX_EDIT_BYTES:
        raise WritePolicyError("Existing files larger than 2 MB cannot be changed")
    if existed:
        if expected_sha256 is None:
            raise WritePolicyError("Existing files require their expected SHA-256 hash")
        actual_sha256 = hashlib.sha256(old_bytes).hexdigest()
        if actual_sha256 != expected_sha256:
            raise WritePolicyError("File changed since it was reviewed; refresh before editing")
        try:
            old_text = old_bytes.decode("utf-8")
        except UnicodeDecodeError as error:
            raise WritePolicyError("Only UTF-8 text files can be changed") from error
    else:
        if expected_sha256 is not None:
            raise WritePolicyError("New files must not provide an expected SHA-256 hash")
        old_text = ""

    new_sha256 = hashlib.sha256(new_bytes).hexdigest()
    if existed and old_bytes == new_bytes:
        return TextChangeResult(str(target), False, None, new_sha256, "")

    diff = "".join(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            content.splitlines(keepends=True),
            fromfile=f"a/{relative.as_posix()}",
            tofile=f"b/{relative.as_posix()}",
        )
    )

    backup_path: Path | None = None
    if existed:
        BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup_path = BACKUP_ROOT / f"{timestamp}-{uuid.uuid4().hex}-{target.name}.bak"
        shutil.copy2(target, backup_path)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=target.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as temporary_file:
            temporary_file.write(new_bytes)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        mode = stat.S_IMODE(target.stat().st_mode) if existed else 0o644
        temporary_path.chmod(mode)
        os.replace(temporary_path, target)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    return TextChangeResult(
        str(target),
        True,
        str(backup_path) if backup_path else None,
        new_sha256,
        diff,
    )