#!/usr/bin/env python3
"""Remove all Gemini / Antigravity agent related files from the container environment.

Default removal targets:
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
  - /tmp/{antigravity*,agy-*,agy_*,agy.*,gemini-*,gemini_*,gemini.*}
  - Antigravity / agy / .gemini entries in ~/.bashrc, ~/.bash_profile, ~/.profile, ~/.zshrc

Safety features:
  - Supports --dry-run to preview everything before deletion.
  - Requires interactive confirmation ("yes") unless -y / --yes is specified.
  - Never follows symlinks into external directories.
  - Detects running agy / antigravity processes (and can optionally stop them with --kill-processes).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import signal
import stat
import sys
import time
from pathlib import Path

HOME_REL_TARGETS = [
    ".gemini",
    ".local/bin/agy",
    ".local/bin/gemini",
    ".local/bin/antigravity",
    ".cache/antigravity",
    ".cache/gemini",
    ".config/antigravity",
    ".config/antigravity-cli",
    ".config/gemini",
    ".config/gemini-cli",
    ".local/share/antigravity",
    ".local/share/gemini",
    ".local/state/antigravity",
    ".local/state/gemini",
]

TMP_PATTERNS = (
    "antigravity*",
    "agy",
    "agy-*",
    "agy_*",
    "agy.*",
    "gemini",
    "gemini-*",
    "gemini_*",
    "gemini.*",
)

SHELL_RC_FILES = (
    ".bashrc",
    ".bash_profile",
    ".profile",
    ".zshrc",
)

# Match Antigravity / agy / .gemini references in shell profile files.
_DIRECT_RC_RE = re.compile(
    r"(antigravity|\.gemini/antigravity|\.gemini/|/\bagy\b|\balias\s+agy=)",
    re.IGNORECASE,
)
_ANTIGRAVITY_COMMENT_RE = re.compile(
    r"^\s*#.*\b(antigravity|agy|gemini[-_ ]?(cli|agent))\b",
    re.IGNORECASE,
)
_LOCAL_BIN_PATH_RE = re.compile(r"\.local/bin")


def format_size(num_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(num_bytes)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


def measure_path(path: Path) -> int:
    """Calculate total size of a file or directory without following symlinks."""
    try:
        st = os.lstat(path)
    except OSError:
        return 0

    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        return st.st_size if stat.S_ISREG(st.st_mode) else 0

    total = 0
    for root, dirs, files in os.walk(path, followlinks=False):
        root_path = Path(root)
        for name in dirs + files:
            try:
                est = os.lstat(root_path / name)
                if stat.S_ISREG(est.st_mode):
                    total += est.st_size
            except OSError:
                continue
    return total


def get_ancestor_pids() -> set[int]:
    """Return PIDs of current process and all its ancestors via /proc."""
    ancestors: set[int] = set()
    pid = os.getpid()
    while pid >= 1 and pid not in ancestors:
        ancestors.add(pid)
        if pid == 1:
            break
        stat_file = Path(f"/proc/{pid}/stat")
        try:
            content = stat_file.read_text(encoding="utf-8", errors="ignore")
            # Fields after the last ')' start with state, then ppid.
            rparen = content.rfind(")")
            if rparen == -1:
                break
            fields = content[rparen + 2 :].split()
            pid = int(fields[1])
        except (OSError, ValueError, IndexError):
            break
    return ancestors


def find_running_agent_processes() -> list[tuple[int, str, bool]]:
    """Return list of (pid, cmdline, is_ancestor) for running agy/antigravity processes."""
    proc_dir = Path("/proc")
    if not proc_dir.is_dir():
        return []

    ancestors = get_ancestor_pids()
    matches: list[tuple[int, str, bool]] = []
    for entry in proc_dir.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == os.getpid():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        parts = [p.decode("utf-8", errors="replace") for p in raw.split(b"\x00") if p]
        if not parts:
            continue
        exe_name = Path(parts[0]).name
        cmdline = " ".join(parts)
        is_agent = (
            exe_name in ("agy", "agentapi")
            or "/.gemini/antigravity-cli/" in cmdline
            or "/.local/bin/agy" in cmdline
        )
        if is_agent:
            matches.append((pid, cmdline, pid in ancestors))
    return matches


def stop_processes(procs: list[tuple[int, str, bool]]) -> None:
    """Terminate non-ancestor agent processes gracefully, then force-kill if needed."""
    killable = [(pid, cmd) for pid, cmd, is_anc in procs if not is_anc and pid != 1]
    if not killable:
        return

    for pid, _ in killable:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except PermissionError as exc:
            print(f"[WARN] Could not SIGTERM pid {pid}: {exc}", file=sys.stderr)

    deadline = time.monotonic() + 3.0
    remaining = [pid for pid, _ in killable]
    while remaining and time.monotonic() < deadline:
        still_alive = []
        for pid in remaining:
            try:
                os.kill(pid, 0)
                still_alive.append(pid)
            except ProcessLookupError:
                pass
            except PermissionError:
                pass
        remaining = still_alive
        if remaining:
            time.sleep(0.1)

    for pid in remaining:
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def discover_home_targets(home: Path) -> list[Path]:
    found: list[Path] = []
    for rel in HOME_REL_TARGETS:
        p = home / rel
        try:
            os.lstat(p)
            found.append(p)
        except FileNotFoundError:
            continue
        except PermissionError as exc:
            print(f"[WARN] Cannot inspect {p}: {exc}", file=sys.stderr)
    return found


def discover_tmp_targets(tmp_dir: Path) -> list[Path]:
    if not tmp_dir.is_dir():
        return []
    found: list[Path] = []
    seen: set[Path] = set()
    for pattern in TMP_PATTERNS:
        for p in tmp_dir.glob(pattern):
            if p not in seen:
                seen.add(p)
                found.append(p)
    found.sort()
    return found


def plan_shell_rc_clean(home: Path) -> list[tuple[Path, list[tuple[int, str]], str]]:
    """Inspect shell RC files and return list of (file_path, [(lineno, line)], new_content)."""
    plans: list[tuple[Path, list[tuple[int, str]], str]] = []
    for rc_name in SHELL_RC_FILES:
        rc_path = home / rc_name
        if not rc_path.is_file() or rc_path.is_symlink():
            continue
        try:
            original = rc_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            print(f"[WARN] Cannot read {rc_path}: {exc}", file=sys.stderr)
            continue

        lines = original.splitlines(keepends=True)
        kept: list[str] = []
        removed: list[tuple[int, str]] = []
        i = 0
        while i < len(lines):
            line = lines[i]
            if _ANTIGRAVITY_COMMENT_RE.search(line):
                removed.append((i + 1, line.rstrip("\r\n")))
                i += 1
                # Also drop an immediately following PATH/export line for ~/.local/bin or agy.
                while i < len(lines) and (
                    _DIRECT_RC_RE.search(lines[i]) or _LOCAL_BIN_PATH_RE.search(lines[i])
                ):
                    removed.append((i + 1, lines[i].rstrip("\r\n")))
                    i += 1
                continue
            if _DIRECT_RC_RE.search(line):
                removed.append((i + 1, line.rstrip("\r\n")))
                i += 1
                continue
            kept.append(line)
            i += 1

        if removed:
            plans.append((rc_path, removed, "".join(kept)))
    return plans


def _handle_remove_readonly(func, path, _exc_info) -> None:
    """Make read-only files/directories writable before retrying deletion."""
    try:
        os.chmod(path, stat.S_IRWXU)
    except OSError:
        pass
    parent = os.path.dirname(path)
    if parent:
        try:
            os.chmod(parent, stat.S_IRWXU)
        except OSError:
            pass
    func(path)


def remove_path(path: Path) -> tuple[bool, str | None]:
    """Delete a file, symlink, or directory tree safely without following symlinks."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return True, None
    except OSError as exc:
        return False, str(exc)

    try:
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            path.unlink()
        else:
            if sys.version_info >= (3, 12):
                shutil.rmtree(path, onexc=_handle_remove_readonly)
            else:
                shutil.rmtree(path, onerror=_handle_remove_readonly)
        return True, None
    except FileNotFoundError:
        return True, None
    except OSError as exc:
        return False, str(exc)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Delete all Gemini / Antigravity agent related files."
    )
    parser.add_argument(
        "--home",
        default=str(Path.home()),
        help="Target home directory (default: current user's $HOME)",
    )
    parser.add_argument(
        "--tmp-dir",
        default="/tmp",
        help="Temporary directory to scan for runtime files (default: /tmp)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview what would be deleted without removing anything",
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Skip interactive confirmation prompt",
    )
    parser.add_argument(
        "--kill-processes",
        action="store_true",
        help="Terminate running non-ancestor agy / antigravity processes before deleting",
    )
    parser.add_argument(
        "--keep-shell-rc",
        action="store_true",
        help="Do not clean Antigravity/agy lines from ~/.bashrc, ~/.zshrc, ~/.profile",
    )
    parser.add_argument(
        "--keep-tmp",
        action="store_true",
        help="Do not clean Gemini/Antigravity files under /tmp",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    home = Path(args.home).expanduser().resolve()
    if not home.is_dir():
        print(f"[ERROR] Home directory does not exist: {home}", file=sys.stderr)
        return 1

    home_targets = discover_home_targets(home)
    tmp_targets = [] if args.keep_tmp else discover_tmp_targets(Path(args.tmp_dir))
    rc_plans = [] if args.keep_shell_rc else plan_shell_rc_clean(home)
    running_procs = find_running_agent_processes()

    if not home_targets and not tmp_targets and not rc_plans:
        print(f"[INFO] No Gemini / Antigravity agent files found under {home}.")
        return 0

    print(f"Home directory : {home}")
    total_bytes = 0

    if home_targets:
        print("\nFiles/directories to delete under $HOME:")
        for p in home_targets:
            sz = measure_path(p)
            total_bytes += sz
            kind = "symlink" if p.is_symlink() else ("dir" if p.is_dir() else "file")
            print(f"  - {p}  [{kind}, {format_size(sz)}]")

    if tmp_targets:
        print(f"\nTemporary files to delete under {args.tmp_dir}:")
        for p in tmp_targets:
            sz = measure_path(p)
            total_bytes += sz
            print(f"  - {p}  [{format_size(sz)}]")

    if rc_plans:
        print("\nShell RC lines to remove:")
        for rc_path, removed_lines, _ in rc_plans:
            print(f"  - {rc_path}:")
            for lineno, text in removed_lines:
                print(f"      L{lineno}: {text}")

    print(f"\nTotal disk space to reclaim: {format_size(total_bytes)}")

    if running_procs:
        print("\n[WARN] Detected running Gemini / Antigravity processes:")
        for pid, cmd, is_anc in running_procs:
            tag = " [current ancestor - will NOT be killed]" if is_anc else ""
            short_cmd = cmd if len(cmd) <= 100 else cmd[:97] + "..."
            print(f"  - PID {pid}: {short_cmd}{tag}")
        if any(is_anc for _, _, is_anc in running_procs):
            print(
                "[TIP] You appear to be running this inside an active agy session. "
                "For a completely clean removal, exit agy and run this script from a normal shell."
            )
        elif not args.kill_processes:
            print(
                "[TIP] Pass --kill-processes (or stop agy first) so background daemons "
                "do not recreate files in ~/.gemini."
            )

    if args.dry_run:
        print("\n[DRY-RUN] No files were deleted.")
        return 0

    if not args.yes:
        try:
            answer = input("\nType 'yes' to permanently delete all items above: ").strip()
        except EOFError:
            print("\n[ABORTED] Non-interactive stdin; pass -y/--yes to confirm.", file=sys.stderr)
            return 2
        if answer != "yes":
            print("[ABORTED] Deletion cancelled.")
            return 0

    if running_procs and args.kill_processes:
        print("\nStopping non-ancestor Gemini / Antigravity processes...")
        stop_processes(running_procs)

    failed = 0
    removed_count = 0
    for p in home_targets + tmp_targets:
        ok, err = remove_path(p)
        if ok:
            removed_count += 1
            print(f"[DELETED] {p}")
        else:
            failed += 1
            print(f"[ERROR] Failed to delete {p}: {err}", file=sys.stderr)

    for rc_path, removed_lines, new_content in rc_plans:
        try:
            rc_path.write_text(new_content, encoding="utf-8")
            print(f"[CLEANED] {rc_path} (removed {len(removed_lines)} line(s))")
        except OSError as exc:
            failed += 1
            print(f"[ERROR] Failed to update {rc_path}: {exc}", file=sys.stderr)

    if failed:
        print(f"\n[FINISHED WITH ERRORS] Removed {removed_count} targets, {failed} error(s).", file=sys.stderr)
        return 1

    print(f"\n[DONE] Removed {removed_count} target(s) (~{format_size(total_bytes)} freed).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
