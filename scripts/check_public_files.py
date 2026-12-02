"""Check files proposed for publication without printing sensitive matches."""

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCKED_PARTS = {'.paperagent', '.venvs', '.venv', '.cache', '.ssh', '.aws', '.azure',
                 'local-deploy', 'migration-history', 'logs', 'sessions'}
BLOCKED_SUFFIXES = {'.pem', '.key', '.p12', '.pfx', '.db', '.sqlite', '.sqlite3', '.log',
                    '.pdf', '.zip', '.pkl', '.index'}
PATTERNS = {
    'api_token': re.compile(r'\bsk-(?:proj-)?[A-Za-z0-9_-]{16,}\b'),
    'github_token': re.compile(r'\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b'),
    'aws_access_key': re.compile(r'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b'),
    'private_key': re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
    'url_credentials': re.compile(r'https?://[^/\s:@]+:[^/\s@]+@'),
    'personal_windows_path': re.compile(r'[A-Za-z]:[\\/]+Users[\\/]+', re.IGNORECASE),
    'personal_home_path': re.compile(r'/(?:Users|home)/[A-Za-z0-9_.-]+/'),
}


def candidates():
    result = subprocess.run(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'],
                            cwd=ROOT, check=True, capture_output=True)
    return sorted({p for p in result.stdout.decode('utf-8').split('\0') if p})


def scan(paths):
    issues = []
    for name in paths:
        path = ROOT / name
        rel = Path(name)
        blocked = (bool(BLOCKED_PARTS.intersection(rel.parts)) or
                   path.suffix.lower() in BLOCKED_SUFFIXES or
                   (path.name.startswith('.env') and path.name != '.env.example') or
                   rel.parts[:2] in {('eval', 'results'), ('corpus', 'papers')} or
                   (len(rel.parts) > 1 and rel.parts[0] == 'corpus' and path.name in {
                       'chunks.jsonl', 'papers_meta.jsonl', 'index_manifest.json', 'acquisition_report.json'}))
        if blocked:
            issues.append({'file': name, 'rule': 'private_or_generated_file'})
        if path.is_symlink():
            issues.append({'file': name, 'rule': 'symlink'})
            continue
        if not path.is_file():
            continue
        if path.stat().st_size > 5 * 1024 * 1024:
            issues.append({'file': name, 'rule': 'large_file'})
        try:
            content = path.read_text(encoding='utf-8')
        except UnicodeError:
            issues.append({'file': name, 'rule': 'unexpected_binary'})
            continue
        for number, line in enumerate(content.splitlines(), 1):
            for rule, pattern in PATTERNS.items():
                if pattern.search(line):
                    issues.append({'file': name, 'line': number, 'rule': rule})
    return issues


def main():
    paths = candidates()
    issues = scan(paths)
    print(json.dumps({'files_checked': len(paths), 'passed': not issues, 'issues': issues},
                     ensure_ascii=False, indent=2))
    return 1 if issues else 0


if __name__ == '__main__':
    raise SystemExit(main())
