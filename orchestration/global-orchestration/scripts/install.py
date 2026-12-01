"""Reversible user-scope install; no provider calls or service changes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import uuid

PACKAGE = Path(__file__).resolve().parents[1]
CLIENTS = ('.agents', '.codex', '.claude')
ALIAS = 'global-orchestrator'
COMPATIBILITY_SKILLS = ('sol-lead-orchestrator', 'quality-orchestrator', 'efficiency-orchestrator')
INSTRUCTIONS = (('.codex', 'AGENTS.md'), ('.claude', 'CLAUDE.md'))
RECEIPT_NAMES = ('receipt.json', 'partial-receipt.json')
RUN_ID = re.compile(r'[0-9a-f]{32}')
HASH = re.compile(r'[0-9a-f]{64}')
BACKUP_NAME = re.compile(r'[0-9]{4,}\.bak')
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
    for parent in [*reversed(path.parents), path]:
        try:
            entry = parent.lstat()
        except FileNotFoundError:
            return
        reparse_point = getattr(entry, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        if stat.S_ISLNK(entry.st_mode) or reparse_point:
            raise ValueError(f'Linked path refused: {parent}')

def absolute_home(home):
    path = Path(home).absolute()
    reject_links(path)
    normalized = Path(os.path.abspath(path))
    if normalized != path:
        reject_links(normalized)
    return normalized

def regular_bytes(path):
    reject_links(path)
    try:
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError(f'Expected a regular file: {path}')
        return path.read_bytes()
    except FileNotFoundError:
        return None

def file_digest(data):
    return None if data is None else sha(data)

def atomic_write(path, data):
    reject_links(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix='.orchestration-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
        reject_links(path)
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
        before = regular_bytes(target)
        after = transform(before)
        if before != after:
            ops[target] = {'before': before, 'after': after}
    for client in CLIENTS:
        root = home / client / 'skills'
        for relative, data in snapshot.items():
            amend(root / 'global-orchestration' / relative, lambda _, data=data: data)
        alias = root / ALIAS / 'SKILL.md'
        amend(alias, lambda before: before if before is not None else
              b'---\nname: global-orchestrator\ndescription: Coordinate substantial projects using the central global orchestration workflow.\n---\n\nRead [Global orchestration](../global-orchestration/SKILL.md). This alias uses the same dispatcher, configuration and evidence gates.\n')
        for name in COMPATIBILITY_SKILLS:
            target = root / name / 'SKILL.md'
            if target.exists():
                content = (f'---\nname: {name}\ndescription: Compatibility entry for the global project orchestration workflow.\n---\n\n'
                               'Read [Global orchestration](../global-orchestration/SKILL.md). Use its single Sol-led dispatcher and independent Astra gate; '
                               'Efficiency conserves capacity without lowering acceptance. Existing reference files are retained for history and rollback.\n').encode()
                amend(target, lambda _, content=content: content)
    for client, name in INSTRUCTIONS:
        target = home / client / name
        amend(target, lambda before: marked(before.decode('utf-8-sig') if before else '').encode())
    for path in ops:
        reject_links(path)
    return ops

def receipt_location(receipt, selected_home):
    receipt = Path(receipt).absolute()
    run = receipt.parent
    backups = run.parent
    codex = backups.parent
    if ('..' in receipt.parts or receipt.name not in RECEIPT_NAMES or not RUN_ID.fullmatch(run.name)
        or backups.name != 'orchestration-backups' or codex.name != '.codex'):
        raise ValueError('Receipt must be in its generated orchestration backup directory')
    home = codex.parent
    if selected_home is not None and absolute_home(selected_home) != home:
        raise ValueError('Receipt home does not match the selected home')
    return receipt, home

def managed_targets(home):
    skill_files = [Path('global-orchestration') / path.relative_to(PACKAGE) for path in package_files()]
    skill_files.extend(Path(name) / 'SKILL.md' for name in (ALIAS, *COMPATIBILITY_SKILLS))
    return {home / client / 'skills' / path for client in CLIENTS for path in skill_files} | {
        home / client / name for client, name in INSTRUCTIONS
    }

def unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('Duplicate receipt field')
    return result

def valid_hash(value):
    return isinstance(value, str) and HASH.fullmatch(value) is not None

def rollback_plan(receipt, home):
    receipt_bytes = regular_bytes(receipt)
    if receipt_bytes is None:
        raise ValueError('Receipt file is missing')
    info = json.loads(receipt_bytes, object_pairs_hook=unique_fields)
    if (not isinstance(info, dict) or info.keys() != {'schemaVersion', 'candidateDigest', 'files'}
        or type(info['schemaVersion']) is not int or info['schemaVersion'] != 1
        or not valid_hash(info['candidateDigest']) or not isinstance(info['files'], list)):
        raise ValueError('Invalid rollback receipt')
    allowed = managed_targets(home)
    seen_targets = set()
    seen_backups = set()
    pending = []
    for row in info['files']:
        if (not isinstance(row, dict) or row.keys() != {'path', 'before', 'after', 'backup'}
            or not isinstance(row['path'], str) or not valid_hash(row['after'])):
            raise ValueError('Invalid rollback receipt row')
        target = Path(row['path'])
        if not target.is_absolute() or target not in allowed or target in seen_targets:
            raise ValueError(f'Unmanaged or repeated rollback target: {target}')
        seen_targets.add(target)
        before, after, backup = row['before'], row['after'], row['backup']
        original = None
        if before is None:
            if backup is not None:
                raise ValueError('Created file must not have a backup')
        else:
            if (not valid_hash(before) or before == after or not isinstance(backup, str)
                or not BACKUP_NAME.fullmatch(backup) or backup in seen_backups):
                raise ValueError('Invalid or repeated rollback backup')
            seen_backups.add(backup)
            original = regular_bytes(receipt.parent / backup)
            if file_digest(original) != before:
                raise ValueError('Backup hash mismatch')
        current = file_digest(regular_bytes(target))
        if current == before:
            continue
        if current != after:
            raise ValueError(f'Installed file diverged; refusing rollback: {target}')
        pending.append((target, before, after, original))
    return pending, len(info['files'])

def rollback(receipt, home=None):
    receipt, managed_home = receipt_location(receipt, home)
    pending, count = rollback_plan(receipt, managed_home)
    restored = 0
    for target, before, after, original in reversed(pending):
        current = file_digest(regular_bytes(target))
        if current == before:
            continue
        if current != after:
            raise ValueError(f'Installed file diverged; refusing rollback: {target}')
        if original is None:
            target.unlink()  # Exact created file only; never recursive deletion.
        else:
            atomic_write(target, original)
        restored += 1
    return {'status':'rolled_back', 'files':restored, 'skipped':count-restored}

def install(home, expected):
    home = absolute_home(home)
    snapshot = package_snapshot()
    actual, _ = digest(snapshot)
    if expected != actual:
        raise ValueError('Candidate digest differs from reviewed bytes')
    ops = operations(home, snapshot)
    if not ops:
        return {'status':'unchanged', 'files':0, 'candidateDigest':actual}
    backup_root = home / '.codex' / 'orchestration-backups' / uuid.uuid4().hex
    reject_links(backup_root)
    backup_root.mkdir(mode=0o700, parents=True)
    receipt = backup_root / 'receipt.json'
    info = {'schemaVersion':1, 'candidateDigest':actual, 'files':[]}
    # Save all originals before the first change. No credentials are read separately.
    for i, (target,change) in enumerate(ops.items()):
        old, data = change['before'], change['after']
        current = regular_bytes(target)
        if current != old:
            raise ValueError('Concurrent edit detected before backup')
        backup = f'{i:04}.bak' if old is not None else None
        if old is not None:
            with (backup_root / backup).open('xb') as stream:
                stream.write(old)
        info['files'].append({'path':str(target), 'before':file_digest(old),
                              'after':sha(data), 'backup':backup})
    atomic_write(receipt, json.dumps(info, indent=2).encode())
    try:
        for row, (target,change) in zip(info['files'], ops.items()):
            data = change['after']
            current = file_digest(regular_bytes(target))
            if current != row['before']:
                raise ValueError('Concurrent edit detected')
            atomic_write(target,data)
            if file_digest(regular_bytes(target)) != row['after']:
                raise ValueError('Readback mismatch')
    except Exception as install_error:
        try:
            rollback(receipt, home)
        except (OSError, ValueError) as rollback_error:
            raise RuntimeError(
                f'Install failed ({install_error}). Rollback stopped ({rollback_error}). Receipt: {receipt}'
            ) from rollback_error
        raise
    return {'status':'installed', 'files':len(ops), 'candidateDigest':actual, 'receipt':str(receipt)}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--home-root', type=Path)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--expected-digest')
    parser.add_argument('--rollback', type=Path)
    args = parser.parse_args()
    if args.rollback:
        print(json.dumps(rollback(args.rollback, args.home_root), indent=2))
    elif args.apply:
        print(json.dumps(install(args.home_root or Path.home(), args.expected_digest), indent=2))
    else:
        actual, rows = digest()
        home = absolute_home(args.home_root or Path.home())
        print(json.dumps({'status':'preview', 'candidateDigest':actual, 'packageFiles':len(rows),
                          'targets':[str(p) for p in operations(home)]}, indent=2))

if __name__ == '__main__':
    main()
