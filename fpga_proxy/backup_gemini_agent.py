#!/usr/bin/env python3
"""Package (and optionally restore) all Gemini / Antigravity agent related files.

Default backup targets (relative to $HOME):
  - ~/.gemini/                      (settings, auth, conversations, brain, config, builtin)
  - ~/.local/bin/agy                (Antigravity CLI binary)
  - ~/.local/bin/gemini             (Gemini CLI binary, if present)
  - ~/.local/bin/antigravity        (Antigravity binary/symlink, if present)
  - ~/.cache/antigravity/           (updater staging & runtime cache)
  - ~/.cache/gemini/                (cache, if present)
  - ~/.config/antigravity*          (XDG config, if present)
  - ~/.config/gemini*               (XDG config, if present)
  - ~/.local/share/antigravity*     (XDG data, if present)
  - ~/.local/share/gemini*          (XDG data, if present)
  - ~/.local/state/antigravity*     (XDG state, if present)
  - ~/.local/state/gemini*          (XDG state, if present)

Archive members are stored relative to $HOME so restoring is as simple as:
  tar -xzf <archive> -C ~
or:
  python3 backup_gemini_agent.py --restore <archive>
"""

from __future__ import annotations

import argparse
import os
import shutil
import stat
import sys
import tarfile
from datetime import datetime
from pathlib import Path

# Relative paths under $HOME to back up.
BINARY_REL_PATHS = [
    ".local/bin/agy",
    ".local/bin/gemini",
    ".local/bin/antigravity",
]

DATA_AND_CONFIG_REL_PATHS = [
    ".gemini",
    ".config/antigravity",
    ".config/antigravity-cli",
    ".config/gemini",
    ".config/gemini-cli",
    ".local/share/antigravity",
    ".local/share/gemini",
    ".local/state/antigravity",
    ".local/state/gemini",
]

CACHE_REL_PATHS = [
    ".cache/antigravity",
    ".cache/gemini",
]


def format_size(num_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(num_bytes)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


def is_special_file(mode: int) -> bool:
    """Return True for sockets, FIFOs, and device nodes that cannot be cleanly archived."""
    return (
        stat.S_ISSOCK(mode)
        or stat.S_ISFIFO(mode)
        or stat.S_ISBLK(mode)
        or stat.S_ISCHR(mode)
    )


def discover_targets(
    home: Path,
    include_binary: bool = True,
    include_cache: bool = True,
) -> list[tuple[Path, str]]:
    """Return list of (absolute_path, archive_rel_path) for existing Gemini agent files."""
    rel_paths: list[str] = list(DATA_AND_CONFIG_REL_PATHS)
    if include_binary:
        rel_paths.extend(BINARY_REL_PATHS)
    if include_cache:
        rel_paths.extend(CACHE_REL_PATHS)

    found: list[tuple[Path, str]] = []
    seen: set[str] = set()
    for rel in rel_paths:
        if rel in seen:
            continue
        seen.add(rel)
        full = home / rel
        try:
            os.lstat(full)
        except FileNotFoundError:
            continue
        except PermissionError as exc:
            print(f"[WARN] Cannot access {full}: {exc}", file=sys.stderr)
            continue
        found.append((full, rel))
    return found


def measure_path(path: Path) -> tuple[int, int, int]:
    """Return (total_bytes, item_count, skipped_special_count) without following symlinks."""
    total_bytes = 0
    item_count = 0
    skipped_special = 0

    try:
        st = os.lstat(path)
    except OSError:
        return 0, 0, 0

    if is_special_file(st.st_mode):
        return 0, 0, 1

    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        return st.st_size if stat.S_ISREG(st.st_mode) else 0, 1, 0

    item_count += 1
    for root, dirs, files in os.walk(path, followlinks=False):
        root_path = Path(root)
        for name in dirs + files:
            entry = root_path / name
            try:
                est = os.lstat(entry)
            except OSError:
                continue
            if is_special_file(est.st_mode):
                skipped_special += 1
                continue
            item_count += 1
            if stat.S_ISREG(est.st_mode):
                total_bytes += est.st_size
    return total_bytes, item_count, skipped_special


def add_path_to_tar(
    tar: tarfile.TarFile,
    abs_path: Path,
    arc_rel: str,
    exclude_abs: Path | None,
) -> tuple[int, int, int]:
    """Add a file, symlink, or directory tree to tar, skipping sockets/FIFOs and vanished files."""
    added = 0
    skipped_special = 0
    warnings = 0

    def _add_single(path: Path, arcname: str) -> bool:
        nonlocal added, skipped_special, warnings
        if exclude_abs is not None:
            try:
                if path.resolve() == exclude_abs:
                    return False
            except OSError:
                pass
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            warnings += 1
            return False
        except PermissionError as exc:
            print(f"[WARN] Permission denied, skipping {path}: {exc}", file=sys.stderr)
            warnings += 1
            return False

        if is_special_file(st.st_mode):
            skipped_special += 1
            return False

        try:
            tar.add(str(path), arcname=arcname, recursive=False)
            added += 1
            return stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode)
        except FileNotFoundError:
            # Transient runtime file vanished mid-archive.
            warnings += 1
            return False
        except (PermissionError, OSError) as exc:
            print(f"[WARN] Failed to archive {path}: {exc}", file=sys.stderr)
            warnings += 1
            return False

    is_dir = _add_single(abs_path, arc_rel)
    if not is_dir:
        return added, skipped_special, warnings

    for root, dirs, files in os.walk(abs_path, followlinks=False):
        dirs.sort()
        files.sort()
        root_path = Path(root)
        rel_root = root_path.relative_to(abs_path)

        for name in dirs:
            entry = root_path / name
            entry_arc = str(Path(arc_rel) / rel_root / name)
            _add_single(entry, entry_arc)

        for name in files:
            entry = root_path / name
            entry_arc = str(Path(arc_rel) / rel_root / name)
            _add_single(entry, entry_arc)

    return added, skipped_special, warnings


def check_extra_binaries(home: Path) -> list[Path]:
    """Check if agy/gemini binaries exist outside $HOME/.local/bin."""
    extras: list[Path] = []
    home_resolved = home.resolve()
    for cmd in ("agy", "gemini"):
        found = shutil.which(cmd)
        if not found:
            continue
        p = Path(found)
        try:
            p.resolve().relative_to(home_resolved)
        except ValueError:
            extras.append(p)
    return extras


def create_backup(args: argparse.Namespace) -> int:
    home = Path(args.home).expanduser().resolve()
    if not home.is_dir():
        print(f"[ERROR] Home directory does not exist: {home}", file=sys.stderr)
        return 1

    targets = discover_targets(
        home,
        include_binary=not args.exclude_binary,
        include_cache=not args.exclude_cache,
    )
    if not targets:
        print(f"[INFO] No Gemini / Antigravity agent files found under {home}.")
        return 0

    print(f"Home directory : {home}")
    print("Matched targets:")
    grand_bytes = 0
    grand_items = 0
    grand_special = 0
    for abs_path, rel in targets:
        size_b, count, special = measure_path(abs_path)
        grand_bytes += size_b
        grand_items += count
        grand_special += special
        suffix = f" ({special} special skipped)" if special else ""
        print(f"  - {abs_path}  [{format_size(size_b)}, {count} items{suffix}]")

    extras = check_extra_binaries(home)
    if extras:
        print("\n[NOTE] Additional binaries found outside $HOME (not packed automatically):")
        for ep in extras:
            print(f"  - {ep}")

    print(
        f"\nTotal estimated: {format_size(grand_bytes)} across {grand_items} items"
        + (f" ({grand_special} sockets/FIFOs will be skipped)" if grand_special else "")
    )

    ext_map = {"gz": ".tar.gz", "xz": ".tar.xz", "none": ".tar"}
    ext = ext_map[args.compression]
    if args.output:
        output_path = Path(args.output).expanduser().resolve()
    else:
        script_dir = Path(__file__).resolve().parent
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = script_dir / f"gemini_agent_backup_{ts}{ext}"

    if args.dry_run:
        print(f"\n[DRY-RUN] Would create archive: {output_path}")
        return 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output_path.with_name(output_path.name + ".part")

    print(f"\nCreating archive: {output_path} (compression={args.compression}) ...")

    mode_map = {"gz": "w:gz", "xz": "w:xz", "none": "w"}
    tar_kwargs: dict[str, object] = {}
    if args.compression == "gz":
        tar_kwargs["compresslevel"] = args.compress_level

    total_added = 0
    total_skipped_special = 0
    total_warnings = 0

    try:
        with tarfile.open(tmp_output, mode_map[args.compression], **tar_kwargs) as tar:
            for abs_path, rel in targets:
                added, skipped_special, warnings = add_path_to_tar(
                    tar, abs_path, rel, exclude_abs=tmp_output.resolve()
                )
                total_added += added
                total_skipped_special += skipped_special
                total_warnings += warnings
        tmp_output.replace(output_path)
    except Exception:
        if tmp_output.exists():
            tmp_output.unlink()
        raise

    archive_size = output_path.stat().st_size
    print(f"\n[DONE] Backup created: {output_path}")
    print(f"  Archive size    : {format_size(archive_size)}")
    print(f"  Items archived  : {total_added}")
    if total_skipped_special:
        print(f"  Sockets skipped : {total_skipped_special}")
    if total_warnings:
        print(f"  Warnings        : {total_warnings}")

    tar_extract_flag = {"gz": "-xzf", "xz": "-xJf", "none": "-xf"}[args.compression]
    print("\nRestore instructions in a new container:")
    print(f"  1) python3 {Path(__file__).name} --restore {output_path}")
    print(f"     (or: tar {tar_extract_flag} {output_path} -C ~)")
    print("  2) ~/.local/bin/agy install   # re-add ~/.local/bin to shell PATH if needed")
    return 0


def restore_backup(args: argparse.Namespace) -> int:
    archive_path = Path(args.restore).expanduser().resolve()
    home = Path(args.home).expanduser().resolve()

    if not archive_path.is_file():
        print(f"[ERROR] Archive does not exist: {archive_path}", file=sys.stderr)
        return 1
    if not home.is_dir():
        print(f"[ERROR] Target home directory does not exist: {home}", file=sys.stderr)
        return 1

    print(f"Restoring {archive_path} -> {home} ...")

    with tarfile.open(archive_path, "r:*") as tar:
        members = tar.getmembers()
        # Validate paths to prevent path traversal outside target home.
        for m in members:
            member_path = Path(m.name)
            if member_path.is_absolute() or ".." in member_path.parts:
                print(f"[ERROR] Unsafe path in archive: {m.name}", file=sys.stderr)
                return 1

        if args.dry_run:
            print(f"[DRY-RUN] Would extract {len(members)} entries into {home}")
            for m in members[:30]:
                print(f"  - {m.name}")
            if len(members) > 30:
                print(f"  ... and {len(members) - 30} more entries")
            return 0

        # Use Python 3.12 data/tar filter when available while preserving symlinks/permissions.
        if hasattr(tarfile, "tar_filter"):
            tar.extractall(path=home, filter="tar")
        else:
            tar.extractall(path=home)

    print(f"[DONE] Extracted {len(members)} entries into {home}.")
    agy_bin = home / ".local/bin/agy"
    if agy_bin.exists():
        print(f"Tip: Run `{agy_bin} install` (or add `{home / '.local/bin'}` to PATH) in your shell.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pack (or restore) all Gemini / Antigravity agent related files."
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Output archive path (default: <script_dir>/gemini_agent_backup_<timestamp>.tar.gz)",
    )
    parser.add_argument(
        "--home",
        default=str(Path.home()),
        help="Target home directory (default: current user's $HOME)",
    )
    parser.add_argument(
        "--compression",
        choices=("gz", "none", "xz"),
        default="gz",
        help="Archive compression format (default: gz)",
    )
    parser.add_argument(
        "--compress-level",
        type=int,
        default=3,
        choices=range(1, 10),
        metavar="1-9",
        help="Gzip compression level when --compression=gz (default: 3, faster for large binaries)",
    )
    parser.add_argument(
        "--exclude-cache",
        action="store_true",
        help="Skip ~/.cache/antigravity and ~/.cache/gemini",
    )
    parser.add_argument(
        "--exclude-binary",
        action="store_true",
        help="Skip CLI binaries under ~/.local/bin (only back up configs/data)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be archived/restored without writing any files",
    )
    parser.add_argument(
        "--restore",
        metavar="ARCHIVE",
        help="Restore a previously created backup archive into --home",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.restore:
        return restore_backup(args)
    return create_backup(args)


if __name__ == "__main__":
    raise SystemExit(main())
