"""Sanitize source files and comments for public export: strip user directives, internal notes, dates, and monorepo references."""
import argparse
import os
from pathlib import Path
import re
import sys

PRIVATE_BLOCK_RE = re.compile(
    r"(?ms)^[ \t]*(?://|#|<!--)[ \t]*ax-private-start.*?^[ \t]*(?://|#|<!--)[ \t]*ax-private-end[^\n]*\n?"
)

HANGUL_RE = re.compile(r"[\uac00-\ud7a3\u1100-\u11ff\u3130-\u318f]")

DROP_COMMENT_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:claude|codex|antigravity|telegram|corgi)\b"
    r"|\buser\s+(?:ruling|said|asked|wants|directive|command|instruction)\b"
    r"|\b(?:AGENTS|CLAUDE|HUMAN|MEMORY)\.md\b"
    r"|(?:\.agents|\.claude)/"
    r"|\[\[ruling\]\]"
    r"|\b(?:DO NOT PUBLISH|INTERNAL ONLY|CONFIDENTIAL)\b"
    r"|\bax\s+(?:lane|wiki|shot|card|sync)\b"
    r"|Made by matter/"
    r")"
)

# Inline monorepo parentheticals or phrases safely cleaned inside doc comments while preserving technical meaning.
COMMENT_REPLACEMENTS = [
    (re.compile(r"\s*\(202[4-9]-\d{2}-\d{2}\)"), ""),
    (re.compile(r"\bmatter/ax/noise\.ax\b"), "stdlib/noise.ax"),
    (re.compile(r"\bmatter/ax/fit\.ax\b"), "stdlib/fit.ax"),
    (re.compile(r"\bmatter/ax\b"), "stdlib"),
    (re.compile(r"\bmatter/gene/src/field/"), "ax-lang/src/field/"),
    (re.compile(r"\bmatter/gene/examples/"), "examples/"),
    (re.compile(r"\bmatter/scene/src/cell\.hlsl\b"), "the GPU noise kernel"),
    (re.compile(r"\bmatter/scene/src/run\.hlsl\b"), "the GPU VM"),
    (re.compile(r"\bmatter/scene/src/surface\.hlsl\b"), "the surface shader"),
    (re.compile(r"\bengine/common/src/texture/formula\.rs\b"), "external shader hosts"),
    (re.compile(r"\s*\(matter/grow/src/solid\.rs\)"), ""),
    (re.compile(r"\s*\(matter/grow/src/form\.rs\)"), ""),
    (re.compile(r"\s*\(matter/gene/compute\.py\)"), ""),
    (re.compile(r"\s*\(matter/scene/src/run\.hlsl\)"), ""),
    (re.compile(r"\s*\(matter/scene/src/cell\.hlsl[^)]*\)"), ""),
    (re.compile(r"\s*\(as the reference host has it[^)]*\)"), ""),
    (re.compile(r"\band\s+run\.hlsl\s+on\s+main\b"), "and the GPU VM"),
    (re.compile(r"\bcell\.hlsl's\s+`chance`"), "the 3D cell `chance`"),
    (re.compile(r":\s*cell\.hlsl's\s+`chance`\."), "."),
    (re.compile(r"\brun\.hlsl\b"), "the GPU VM"),
    (re.compile(r"\bsurface\.hlsl\b"), "the surface shader"),
    (re.compile(r"\bmatter/grow/src/ax\.rs\b"), "ax-geom"),
    (re.compile(r"\bmatter/gene/src/field/surface\.rs\b"), "ax-lang"),
    (re.compile(r"\bmatter/scene/src/\S+"), "the shader host"),
    (re.compile(r"\baxiom-gene\b"), "ax-lang"),
    (re.compile(r"\baxiom_gene::field\b"), "ax_lang"),
    (re.compile(r"\baxiom-space\b"), "ax-space"),
    (re.compile(r"\baxiom_space\b"), "ax_space"),
    (re.compile(r"\baxiom-ax\b"), "ax"),
    (re.compile(r"for\s+`gene\s+NAME\s+grow\s+SIZE\s+ax\s+automata\.RULE`"), "for cellular automata and reaction-diffusion systems"),
    (re.compile(r"downstream\s+`\.gene`\s+curves"), "downstream scalar curves"),
    (re.compile(r"\bFor a gene:"), "For a surface signal:"),
]

# Detect remaining monorepo leakage in a comment line after safe rewrites.
RESIDUAL_MONOREPO_RE = re.compile(
    r"(?:"
    r"\b(?:matter|engine|store|skin|face|body|cloth|terrain|woods|sculpt)/"
    r"|\baxiom\.toml\b|\baxiom-matter\b|\baxiom-native\b|\baxiom-scene\b|\baxiom-weld\b|\baxiom-kit\b"
    r"|\b(?:cell|run|automaton)\.hlsl\b"
    r")"
)

SKIP_DIRS = {".git", "target", "build", "dist", "__pycache__"}
SELF_SCRIPTS = {"scripts/audit.py", "scripts/sanitize.py", "axlang/audit.py", "axlang/sanitize.py"}


def find_line_comment_start(line: str) -> int:
    """Return index of `//` outside double-quoted or raw string literals, or -1."""
    in_str = False
    esc = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "/" and i + 1 < n and line[i + 1] == "/":
            return i
        i += 1
    return -1


def clean_comment_text(comment: str) -> str | None:
    """Clean one `//...` comment body. Return None if the comment should be removed completely."""
    if HANGUL_RE.search(comment) or DROP_COMMENT_RE.search(comment):
        return None
    out = comment
    for rx, repl in COMMENT_REPLACEMENTS:
        out = rx.sub(repl, out)
    if RESIDUAL_MONOREPO_RE.search(out):
        return None
    return out


def sanitize_code_text(text: str) -> str:
    text = PRIVATE_BLOCK_RE.sub("", text)
    out_lines: list[str] = []
    for raw in text.splitlines(keepends=True):
        eol = "\r\n" if raw.endswith("\r\n") else ("\n" if raw.endswith("\n") else "")
        line = raw[:-len(eol)] if eol else raw
        idx = find_line_comment_start(line)
        if idx == -1:
            out_lines.append(raw)
            continue
        code_part = line[:idx]
        comment_part = line[idx:]
        cleaned = clean_comment_text(comment_part)
        if cleaned is None:
            if code_part.strip():
                out_lines.append(code_part.rstrip() + eol)
            # Pure comment line removed completely.
        else:
            out_lines.append(code_part + cleaned.rstrip() + eol)
    return "".join(out_lines)


def sanitize_markdown_text(text: str) -> str:
    text = PRIVATE_BLOCK_RE.sub("", text)
    out_lines: list[str] = []
    for raw in text.splitlines(keepends=True):
        eol = "\r\n" if raw.endswith("\r\n") else ("\n" if raw.endswith("\n") else "")
        line = raw[:-len(eol)] if eol else raw
        if HANGUL_RE.search(line) or DROP_COMMENT_RE.search(line):
            continue
        cleaned = line
        for rx, repl in COMMENT_REPLACEMENTS:
            cleaned = rx.sub(repl, cleaned)
        if RESIDUAL_MONOREPO_RE.search(cleaned):
            continue
        out_lines.append(cleaned + eol)
    return "".join(out_lines)


def sanitize_file(path: Path, check_only: bool = False) -> bool:
    ext = path.suffix.lower()
    if ext not in {".rs", ".ax", ".md"}:
        return False
    original = path.read_text(encoding="utf-8")
    updated = sanitize_markdown_text(original) if ext == ".md" else sanitize_code_text(original)
    if updated == original:
        return False
    if not check_only:
        path.write_text(updated, encoding="utf-8", newline="")
    return True


def sanitize_tree(root: Path, check_only: bool = False) -> list[str]:
    changed: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            rel = fpath.relative_to(root).as_posix()
            if rel in SELF_SCRIPTS:
                continue
            if sanitize_file(fpath, check_only=check_only):
                changed.append(rel)
    return changed


def main() -> int:
    parser = argparse.ArgumentParser(description="Sanitize comments, user directives, and monorepo references for public staging")
    parser.add_argument("root", nargs="?", type=Path, default=Path("."), help="Directory to sanitize")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if any file requires sanitization")
    args = parser.parse_args()

    changed = sanitize_tree(args.root.resolve(), check_only=args.check)
    if args.check:
        if changed:
            print(f"sanitize check failed: {len(changed)} file(s) contain unsanitized comments/directives:", file=sys.stderr)
            for rel in changed:
                print(f"  - {rel}", file=sys.stderr)
            return 1
        print("sanitize: ok (0 files require changes)")
        return 0

    print(f"sanitized {len(changed)} file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
