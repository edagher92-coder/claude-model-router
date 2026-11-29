"""Reversible user-scope install; no provider calls or service changes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import uuid

PACKAGE = Path(__file__).resolve().parents[1]
MARKER_START = '<!-- GLOBAL-ORCHESTRATION:START -->'
MARKER_END = '<!-- GLOBAL-ORCHESTRATION:END -->'
BLOCK = '''<!-- GLOBAL-ORCHESTRATION:START -->
## Global project orchestration (2026-11-29)

For substantial projects use the global-orchestration skill in this client's user skill directory. Optimise output quality, total effort and project completion time together. Prefer 6.2 Sol as lead where verified, bounded 6.1 Terra/Sol helpers for verifiable low-risk work, and independent 6.2 Astra acceptance for substantial frozen candidates. Terra and Luna are logical roles; never invent model IDs or claim an invocation from a role label. Keep simple work solo, preserve one integration owner, bound parallelism and stop scouts after their packet.

This supersedes older Quality/Efficiency/Sol role assignments for this project workflow while preserving privacy, account/tenant boundaries, usage reserves, and human approval gates. On native Claude preserve provider-valid model choices and the existing stricter stakes/cloud routing controls; GPT execution requires a verified bridge or explicit handoff. Skills cannot force ChatGPT models or all existing chats. Record installed, loaded, executed, tested and reviewed separately. No background monitor is implied.
<!-- GLOBAL-ORCHESTRATION:END -->'''

def sha(data):
    return hashlib.sha256(data).hexdigest()

def package_files():
    return sorted(p for p in PACKAGE.rglob('*') if p.is_file()
                  and '__pycache__' not in p.parts and p.suffix != '.pyc')

def package_snapshot():
    return {p.relative_to(PACKAGE): p.read_bytes() for p in package_files()}

def digest(snapshot=None):
    snapshot = package_snapshot() if snapshot is None else snapshot
    rows = sorted([[p.as_posix(), sha(data)] for p, data in snapshot.items()])
    return sha(json.dumps(rows, separators=(',', ':')).encode()), rows

def reject_links(path):
    for parent in [path, *path.parents]:
        if parent.is_symlink() or (hasattr(parent, 'is_junction') and parent.is_junction()):
            raise ValueError('Linked install target refused')

def atomic_write(path, data):
    reject_links(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix='.orchestration-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)

def marked(text):
    if text.count(MARKER_START) != text.count(MARKER_END) or text.count(MARKER_START) > 1:
        raise ValueError('Malformed global marker; reconcile manually')
    if MARKER_START in text:
        return re.sub(re.escape(MARKER_START)+r'.*?'+re.escape(MARKER_END), lambda _: BLOCK, text, flags=re.S)
    return text.rstrip() + '\n\n' + BLOCK + '\n'

def operations(home, snapshot=None):
    snapshot = package_snapshot() if snapshot is None else snapshot
    ops = {}
    def amend(target, transform):
        reject_links(target)
        before = target.read_bytes() if target.exists() else None
        after = transform(before)
        if before != after:
            ops[target] = {'before': before, 'after': after}
    for client in ['.agents', '.codex', '.claude']:
        root = home / client / 'skills'
        for relative, data in snapshot.items():
            amend(root / 'global-orchestration' / relative, lambda _, data=data: data)
        alias = root / 'global-orchestrator' / 'SKILL.md'
        if not alias.exists():
            amend(alias, lambda _: b'---\nname: global-orchestrator\ndescription: Coordinate substantial projects using the central global orchestration workflow.\n---\n\nRead [Global orchestration](../global-orchestration/SKILL.md). This alias uses the same dispatcher, configuration and evidence gates.\n')
        for name in ['sol-lead-orchestrator', 'quality-orchestrator', 'efficiency-orchestrator']:
            target = root / name / 'SKILL.md'
            if target.exists():
                content = (f'---\nname: {name}\ndescription: Compatibility entry for the global project orchestration workflow.\n---\n\n'
                               'Read [Global orchestration](../global-orchestration/SKILL.md). Use its single Sol-led dispatcher and independent Astra gate; '
                               'Efficiency conserves capacity without lowering acceptance. Existing reference files are retained for history and rollback.\n').encode()
                amend(target, lambda _, content=content: content)
    for client, name in [('.codex', 'AGENTS.md'), ('.claude', 'CLAUDE.md')]:
        target = home / client / name
        amend(target, lambda before: marked(before.decode('utf-8-sig') if before else '').encode())
    for path in ops:
        reject_links(path)
    return ops

def rollback(receipt):
    info = json.loads(receipt.read_text())
    # Preflight every path before any rollback mutation.
    for row in info['files']:
        target = Path(row['path'])
        reject_links(target)
        if not target.is_file() or sha(target.read_bytes()) != row['after']:
            raise ValueError('Installed file diverged; refusing rollback')
        if row['before'] is not None:
            backup = receipt.parent / row['backup']
            reject_links(backup)
            if sha(backup.read_bytes()) != row['before']:
                raise ValueError('Backup hash mismatch')
    for row in reversed(info['files']):
        target = Path(row['path'])
        if row['before'] is None:
            target.unlink()  # Exact created file only; never recursive deletion.
        else:
            atomic_write(target, (receipt.parent / row['backup']).read_bytes())
    return {'status':'rolled_back', 'files':len(info['files'])}

def install(home, expected):
    snapshot = package_snapshot()
    actual, _ = digest(snapshot)
    if expected != actual:
        raise ValueError('Candidate digest differs from reviewed bytes')
    ops = operations(home, snapshot)
    if not ops:
        return {'status':'unchanged', 'files':0, 'candidateDigest':actual}
    backup_root = home / '.codex' / 'orchestration-backups' / uuid.uuid4().hex
    reject_links(backup_root)
    backup_root.mkdir(parents=True)
    receipt = backup_root / 'receipt.json'
    info = {'schemaVersion':1, 'candidateDigest':actual, 'files':[]}
    # Save all originals before the first change. No credentials are read separately.
    for i, (target,change) in enumerate(ops.items()):
        old, data = change['before'], change['after']
        current = target.read_bytes() if target.exists() else None
        if current != old:
            raise ValueError('Concurrent edit detected before backup')
        backup = f'{i:04}.bak' if old is not None else None
        if old is not None:
            (backup_root / backup).write_bytes(old)
        info['files'].append({'path':str(target), 'before':sha(old) if old is not None else None,
                              'after':sha(data), 'backup':backup})
    atomic_write(receipt, json.dumps(info, indent=2).encode())
    completed = []
    try:
        for row, (target,change) in zip(info['files'], ops.items()):
            data = change['after']
            current = sha(target.read_bytes()) if target.exists() else None
            if current != row['before']:
                raise ValueError('Concurrent edit detected')
            atomic_write(target,data)
            completed.append(row)
            if sha(target.read_bytes()) != row['after']:
                raise ValueError('Readback mismatch')
    except Exception:
        partial = backup_root / 'partial-receipt.json'
        atomic_write(partial, json.dumps({**info, 'files':completed}).encode())
        rollback(partial)
        raise
    return {'status':'installed', 'files':len(ops), 'candidateDigest':actual, 'receipt':str(receipt)}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--home-root', type=Path, default=Path.home())
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--expected-digest')
    parser.add_argument('--rollback', type=Path)
    args = parser.parse_args()
    if args.rollback:
        print(json.dumps(rollback(args.rollback), indent=2))
    elif args.apply:
        print(json.dumps(install(args.home_root, args.expected_digest), indent=2))
    else:
        actual, rows = digest()
        print(json.dumps({'status':'preview', 'candidateDigest':actual, 'packageFiles':len(rows),
                          'targets':[str(p) for p in operations(args.home_root)]}, indent=2))

if __name__ == '__main__':
    main()
