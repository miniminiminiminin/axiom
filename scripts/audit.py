"""Blocking privacy, secret, user-directive, comment, monorepo-leak, and binary audit gate."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

# Build local-path detection patterns without spelling literal drive/home strings in source.
_DRIVE = r"[A-Za-z]:" + r"[\\/]+"
_HOME_DIRS = ("projects", "Users", "home")
_ABS_PATH_RX = re.compile(
    _DRIVE + r"(?:" + "|".join(_HOME_DIRS) + r")[\\/]"
    + r"|/(?:Users|home)/[A-Za-z0-9._-]+/"
    + r"|AppData" + r"[\\/]+" + r"Local"
)

EMAIL_RX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
EMAIL_ALLOW_DOMAINS = {"example.com", "example.org", "example.net", "users.noreply.github.com"}

PHONE_RX = re.compile(
    r"(?:\+82[-.\s]?1[0-9][-.\s]?\d{3,4}[-.\s]?\d{4}|\b01[016789]-\d{3,4}-\d{4}\b)"
)

PRIVATE_IP_RX = re.compile(
    r"\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)

SECRET_RULES = [
    ("SECRET_PRIVATE_KEY", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----")),
    ("SECRET_GITHUB_TOKEN", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{24,}\b|\bgithub_pat_[A-Za-z0-9_]{30,}\b")),
    ("SECRET_AWS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("SECRET_GOOGLE_KEY", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b")),
    ("SECRET_API_SK", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9\-_]{20,}\b")),
    ("SECRET_SLACK", re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}\b")),
    ("SECRET_TELEGRAM_BOT", re.compile(r"\b\d{8,11}:[A-Za-z0-9_-]{30,}\b")),
    ("SECRET_BEARER", re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]{20,}=*")),
    (
        "SECRET_ASSIGN",
        re.compile(
            r"""(?i)\b(?:api_key|apikey|secret_key|access_token|auth_token|private_key|client_secret|db_password|passwd)\s*[:=]\s*["'][^"'\s]{8,}["']"""
        ),
    ),
]

HANGUL_RX = re.compile(r"[\uac00-\ud7a3\u1100-\u11ff\u3130-\u318f]")

DIRECTIVE_RX = re.compile(
    r"(?i)(?:"
    r"\b(?:claude|codex|antigravity|telegram|corgi|windsurf|cursorrules)\b"
    r"|\buser\s+(?:ruling|said|asked|wants|directive|command|instruction)\b"
    r"|\b(?:AGENTS|CLAUDE|HUMAN|MEMORY)\.md\b"
    r"|(?:\.agents|\.claude)/"
    r"|\bax-private(?:-(?:start|end))?\b"
    r"|\b(?:DO NOT PUBLISH|INTERNAL ONLY|CONFIDENTIAL)\b"
    r"|\[\[ruling\]\]"
    r"|\bax\s+(?:lane|wiki|shot|card|sync)\b"
    r")"
)

INTERNAL_DATE_COMMENT_RX = re.compile(r"(?:^|//|#|<!--).*\(\s*202[4-9]-\d{2}-\d{2}\s*\)")

MONOREPO_RX = re.compile(
    r"(?:"
    r"\b(?:matter|engine|store|skin|face|body|cloth|terrain|woods|sculpt)/"
    r"|\baxiom\.toml\b"
    r"|\baxiom_gene\b|\baxiom-gene\b|\baxiom-matter\b|\baxiom-native\b|\baxiom-scene\b"
    r"|\baxiom-weld\b|\baxiom-kit\b|\baxiom-hair\b|\baxiom-face\b|\baxiom-bake\b"
    r"|\baxiom-space\b|\baxiom_space\b|\baxiom-ax\b|\bardel\b"
    r"|\b(?:cell|run|automaton|surface)\.hlsl\b"
    r"|\b(?:dermis|livingskin|hanacut|selene|beast)\.ax\b"
    r"|\btwins/\b"
    r")"
)

FORBIDDEN_EXTS = {
    ".env", ".pem", ".key", ".p12", ".pfx", ".jks", ".kdbx",
    ".npz", ".npy", ".ckpt", ".safetensors", ".pt", ".pth", ".onnx",
    ".axh", ".z", ".exe", ".dll", ".so", ".dylib", ".pdb", ".wasm",
}

FORBIDDEN_FILENAMES = {
    ".env", ".env.local", ".env.production", "id_rsa", "id_ed25519",
    "credentials.json", "secrets.json", "secrets.toml", ".netrc", ".npmrc", ".pypirc",
}

SKIP_DIRS = {".git", "target", "build", "dist", "__pycache__", ".venv", "node_modules"}
SELF_SCRIPTS = {"scripts/audit.py", "scripts/sanitize.py", "axlang/audit.py", "axlang/sanitize.py"}

TEXT_EXTS = {
    ".rs", ".ax", ".toml", ".md", ".txt", ".yml", ".yaml", ".json",
    ".py", ".sh", ".ps1", ".cmd", ".c", ".h", ".cu", ".cuh",
    ".wgsl", ".hlsl", ".glsl", ".html", ".css", ".js", ".gitignore", ".gitattributes", "",
}


def current_usernames() -> list[str]:
    names = []
    for var in ("USERNAME", "USER", "LOGNAME"):
        val = os.environ.get(var, "").strip()
        if len(val) >= 4 and val.lower() not in {"root", "user", "runner", "admin", "ubuntu", "github", "actions"}:
            if val not in names:
                names.append(val)
    return names


def audit_tree(root: Path, strict: bool = True) -> list[str]:
    findings: list[str] = []
    user_rxs = [re.compile(r"\b" + re.escape(u) + r"\b", re.I) for u in current_usernames()] if strict else []

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            rel = fpath.relative_to(root).as_posix()

            lower = fname.lower()
            if lower in FORBIDDEN_FILENAMES or lower.startswith(".env."):
                findings.append(f"{rel}: [FORBIDDEN_FILE] sensitive file must never be staged")
                continue
            ext = fpath.suffix.lower()
            if ext in FORBIDDEN_EXTS:
                findings.append(f"{rel}: [FORBIDDEN_FILE] forbidden extension `{ext}` in source tree")
                continue

            if rel in SELF_SCRIPTS or ext not in TEXT_EXTS:
                continue

            try:
                raw = fpath.read_bytes()
            except OSError as exc:
                findings.append(f"{rel}: [READ_ERROR] {exc}")
                continue
            if b"\x00" in raw[:4096]:
                findings.append(f"{rel}: [FORBIDDEN_BINARY] unexpected binary file in source tree")
                continue

            text = raw.decode("utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), 1):
                if HANGUL_RX.search(line):
                    findings.append(f"{rel}:{lineno}: [USER_DIRECTIVE_LANG] non-English Hangul text found")
                if _ABS_PATH_RX.search(line):
                    findings.append(f"{rel}:{lineno}: [PII_PATH] local filesystem path found")
                for m in EMAIL_RX.finditer(line):
                    domain = m.group(0).rsplit("@", 1)[1].lower()
                    if domain not in EMAIL_ALLOW_DOMAINS:
                        findings.append(f"{rel}:{lineno}: [PII_EMAIL] email address `{m.group(0)}`")
                if PHONE_RX.search(line):
                    findings.append(f"{rel}:{lineno}: [PII_PHONE] phone number pattern found")
                if PRIVATE_IP_RX.search(line):
                    findings.append(f"{rel}:{lineno}: [PII_PRIVATE_IP] private network IP found")
                for urx in user_rxs:
                    if urx.search(line):
                        findings.append(f"{rel}:{lineno}: [PII_USERNAME] local username found")
                for code, srx in SECRET_RULES:
                    if srx.search(line):
                        findings.append(f"{rel}:{lineno}: [{code}] potential secret or credential found")
                if DIRECTIVE_RX.search(line):
                    findings.append(f"{rel}:{lineno}: [USER_DIRECTIVE] internal directive or agent marker found: {line.strip()[:90]}")
                if INTERNAL_DATE_COMMENT_RX.search(line):
                    findings.append(f"{rel}:{lineno}: [INTERNAL_DATE] internal session date stamp found in comment")
                if MONOREPO_RX.search(line):
                    findings.append(f"{rel}:{lineno}: [MONOREPO_LEAK] private monorepo reference found: {line.strip()[:90]}")

    return findings


def audit_binary(binary_path: Path, strict: bool = True) -> list[str]:
    findings: list[str] = []
    if not binary_path.is_file():
        return [f"{binary_path}: [BINARY_MISSING] binary not found"]
    data = binary_path.read_bytes()
    forbidden_bytes = [
        b"axiom.toml",
        b"matter/beasts",
        b"matter/ax",
        b"matter/genes",
        b"axiom_gene",
        b"cell.hlsl",
        b"run.hlsl",
        b"body/references",
        b"store/runs",
    ]
    if strict:
        for u in current_usernames():
            forbidden_bytes.append(u.encode("utf-8"))
    for needle in forbidden_bytes:
        if needle in data:
            findings.append(f"{binary_path.name}: [BINARY_LEAK] compiled binary contains forbidden byte string {needle!r}")
    bin_path_rx = re.compile(
        rb"[A-Za-z]:\\(?:Users|projects)\\|/(?:Users|home)/[A-Za-z0-9._-]+/"
    )
    if m := bin_path_rx.search(data):
        findings.append(f"{binary_path.name}: [BINARY_PATH_LEAK] compiled binary contains local path prefix {m.group(0)!r} (use --remap-path-prefix)")
    return findings


def audit_git(root: Path, strict: bool = True) -> list[str]:
    if not (root / ".git").exists():
        return []
    findings: list[str] = []
    proc = subprocess.run(
        ["git", "log", "--format=%H%x1f%an%x1f%ae%x1f%cn%x1f%ce%x1f%B%x1e"],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        return []
    user_rxs = [re.compile(r"\b" + re.escape(u) + r"\b", re.I) for u in current_usernames()] if strict else []
    for rec in filter(None, proc.stdout.split("\x1e")):
        parts = rec.strip().split("\x1f")
        if len(parts) < 6:
            continue
        sha, an, ae, cn, ce, body = parts[0][:8], parts[1], parts[2], parts[3], parts[4], parts[5]
        for label, email in (("author", ae), ("committer", ce)):
            if "@" in email:
                dom = email.rsplit("@", 1)[1].lower()
                if dom not in EMAIL_ALLOW_DOMAINS:
                    findings.append(f"git:{sha}: [GIT_PII_EMAIL] {label} email `{email}` is not a noreply/example address")
        for label, text in (("author", an), ("committer", cn), ("message", body)):
            if HANGUL_RX.search(text):
                findings.append(f"git:{sha}: [GIT_DIRECTIVE_LANG] Hangul found in commit {label}")
            if DIRECTIVE_RX.search(text):
                findings.append(f"git:{sha}: [GIT_DIRECTIVE] internal directive/tool marker in commit {label}")
            if MONOREPO_RX.search(text):
                findings.append(f"git:{sha}: [GIT_MONOREPO_LEAK] monorepo reference in commit {label}")
            for urx in user_rxs:
                if urx.search(text):
                    findings.append(f"git:{sha}: [GIT_USERNAME] local username in commit {label}")
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit repository and binary for PII, secrets, directives, and monorepo leaks")
    parser.add_argument("root", nargs="?", type=Path, default=Path("."), help="Repository root to audit")
    parser.add_argument("--strict", action="store_true", help="Also fail on local OS username matches")
    parser.add_argument("--check-git", action="store_true", help="Also audit git commit messages and author/committer emails")
    parser.add_argument("--binary", type=Path, action="append", default=[], help="Compiled binary path(s) to scan for leaked strings")
    args = parser.parse_args()

    root = args.root.resolve()
    findings = audit_tree(root, strict=args.strict)
    if args.check_git:
        findings.extend(audit_git(root, strict=args.strict))
    for b in args.binary:
        findings.extend(audit_binary(b, strict=args.strict))

    if findings:
        print(f"AUDIT FAILED: {len(findings)} issue(s) found:", file=sys.stderr)
        for item in findings[:80]:
            print(f"  - {item}", file=sys.stderr)
        if len(findings) > 80:
            print(f"  ... and {len(findings) - 80} more", file=sys.stderr)
        return 1

    checked = "tree"
    if args.check_git:
        checked += " + git"
    if args.binary:
        checked += f" + {len(args.binary)} binary"
    print(f"audit: ok ({checked}, 0 leaks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
