from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).with_name('install.py').resolve()
spec = importlib.util.spec_from_file_location('installer', SCRIPT)
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)

class InstallTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.home = Path(self.temp.name)
        (self.home / '.codex').mkdir()
        (self.home / '.codex/config.toml').write_text('model = "gpt-6.1-sol"\nmodel_reasoning_effort = "high"\n[features]\nfoo = true\n')
        (self.home / '.claude').mkdir()
        (self.home / '.claude/CLAUDE.md').write_text('Native stakes controls remain.\n')

    def tearDown(self):
        self.temp.cleanup()

    def install_receipt(self):
        return Path(installer.install(self.home, installer.digest()[0])['receipt'])

    def run_cli(self, *args, cwd=None):
        return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)],
                              cwd=cwd or self.home, capture_output=True, text=True)

    def test_roundtrip_restores_originals_and_removes_only_created_files(self):
        original = (self.home / '.codex/config.toml').read_bytes()
        info = installer.install(self.home, installer.digest()[0])
        self.assertEqual(info['status'], 'installed')
        self.assertEqual(original, (self.home / '.codex/config.toml').read_bytes())
        self.assertEqual(installer.rollback(Path(info['receipt']))['status'], 'rolled_back')
        self.assertEqual(original, (self.home / '.codex/config.toml').read_bytes())
        self.assertFalse((self.home / '.agents/skills/global-orchestration/SKILL.md').exists())

    def test_idempotent_install_preserves_manual_model(self):
        (self.home / '.codex/config.toml').write_text('model = "manual-model"\n')
        installer.install(self.home, installer.digest()[0])
        self.assertEqual(installer.install(self.home, installer.digest()[0])['status'], 'unchanged')
        self.assertEqual((self.home / '.codex/config.toml').read_text(), 'model = "manual-model"\n')

    def test_wrong_candidate_cannot_write(self):
        with self.assertRaises(ValueError):
            installer.install(self.home, '0'*64)
        self.assertFalse((self.home / '.agents').exists())

    def test_digest_uses_same_filename_order_independent_of_platform(self):
        snapshot = {Path('policy.json'): b'policy', Path('SKILL.md'): b'skill'}
        reversed_snapshot = dict(reversed(list(snapshot.items())))
        digest, rows = installer.digest(snapshot)
        self.assertEqual(digest, installer.digest(reversed_snapshot)[0])
        self.assertEqual([row[0] for row in rows], ['SKILL.md', 'policy.json'])

    def test_named_profiles_preserved_with_explicit_alternative_root(self):
        target = self.home / '.codex/config.toml'
        before = b'model = "manual"\r\n[profiles.speed]\r\nmodel = "gpt-6.1-sol"\r\n'
        target.write_bytes(before)
        installer.install(self.home, installer.digest()[0])
        self.assertEqual(before, target.read_bytes())

    def test_unsupported_candidate_never_replaces_host_defaults(self):
        target = self.home / '.codex/config.toml'
        target.write_bytes(b'model = "gpt-6.1-sol" # default\r\n[profiles.speed]\r\nmodel = "gpt-6.1-sol"\r\n')
        installer.install(self.home, installer.digest()[0])
        self.assertEqual(target.read_bytes(), b'model = "gpt-6.1-sol" # default\r\n[profiles.speed]\r\nmodel = "gpt-6.1-sol"\r\n')

    def test_concurrent_instruction_change_after_plan_is_not_overwritten(self):
        target = self.home / '.claude/CLAUDE.md'
        original = installer.operations
        def injected(home, snapshot=None):
            result = original(home, snapshot)
            target.write_text('new user restriction')
            return result
        installer.operations = injected
        try:
            with self.assertRaises(ValueError):
                installer.install(self.home, installer.digest()[0])
        finally:
            installer.operations = original
        self.assertEqual(target.read_text(), 'new user restriction')
        self.assertFalse((self.home / '.agents/skills/global-orchestration/SKILL.md').exists())

    def test_rollback_preflight_preserves_divergent_user_work(self):
        info = installer.install(self.home, installer.digest()[0])
        target = self.home / '.codex/AGENTS.md'
        target.write_text('user edit')
        with self.assertRaises(ValueError):
            installer.rollback(Path(info['receipt']))
        self.assertEqual(target.read_text(), 'user edit')
        self.assertTrue((self.home / '.agents/skills/global-orchestration/SKILL.md').exists())

    def test_existing_legacy_entry_is_redirected_and_reference_retained(self):
        target = self.home / '.agents/skills/sol-lead-orchestrator'
        target.mkdir(parents=True)
        (target / 'SKILL.md').write_text('old')
        (target / 'history.md').write_text('preserve')
        installer.install(self.home, installer.digest()[0])
        self.assertIn('../global-orchestration/SKILL.md', (target / 'SKILL.md').read_text())
        self.assertEqual((target / 'history.md').read_text(), 'preserve')

    def test_marker_replacement_and_invalid_marker(self):
        self.assertEqual(installer.marked(installer.marked('hello')), installer.marked('hello'))
        with self.assertRaises(ValueError):
            installer.marked(installer.MARKER_START)

    def test_claude_model_and_hooks_unmodified(self):
        settings = self.home / '.claude/settings.json'
        settings.write_text('{"model":"native","hooks":{"guard":"retain"}}')
        before = settings.read_bytes()
        installer.install(self.home, installer.digest()[0])
        self.assertEqual(settings.read_bytes(), before)
        self.assertIn('Native stakes controls remain.', (self.home / '.claude/CLAUDE.md').read_text())

    def test_failed_write_rolls_back_completed_writes(self):
        original = installer.atomic_write
        count = 0
        def injected(path, data):
            nonlocal count
            original(path, data)
            count += 1
            if count == 4:
                raise OSError('injected failure after file replacement')
        with patch.object(installer, 'atomic_write', side_effect=injected):
            with self.assertRaises(OSError):
                installer.install(self.home, installer.digest()[0])
        self.assertEqual((self.home / '.codex/config.toml').read_text().splitlines()[0], 'model = "gpt-6.1-sol"')
        self.assertFalse(any(path.is_file() for path in (self.home / '.agents').rglob('*')))

    def test_full_receipt_rolls_back_after_install_process_exits_mid_write(self):
        crash = """
import importlib.util
import os
from pathlib import Path
import sys

spec = importlib.util.spec_from_file_location('installer', sys.argv[1])
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)
original = installer.atomic_write
writes = 0

def exit_after_second_target(path, data):
    global writes
    original(path, data)
    if path.name != 'receipt.json':
        writes += 1
        if writes == 2:
            os._exit(74)

installer.atomic_write = exit_after_second_target
installer.install(Path(sys.argv[2]), installer.digest()[0])
"""
        existing = self.home / '.agents/skills/global-orchestration' / next(iter(installer.package_snapshot()))
        existing.parent.mkdir(parents=True)
        existing.write_bytes(b'prior skill content')
        child = subprocess.run([sys.executable, '-c', crash, str(SCRIPT), str(self.home)],
                               capture_output=True, text=True)
        self.assertEqual(child.returncode, 74, child.stderr)
        receipt, = (self.home / '.codex/orchestration-backups').glob('*/receipt.json')
        rows = json.loads(receipt.read_bytes())['files']
        self.assertNotEqual(existing.read_bytes(), b'prior skill content')
        self.assertTrue(Path(rows[1]['path']).is_file())
        self.assertFalse(Path(rows[2]['path']).exists())
        self.assertEqual(installer.rollback(receipt), {
            'status': 'rolled_back', 'files': 2, 'skipped': len(rows) - 2,
        })
        self.assertEqual(existing.read_bytes(), b'prior skill content')
        self.assertFalse(Path(rows[1]['path']).exists())
        self.assertEqual(installer.rollback(receipt)['files'], 0)

    def test_rollback_can_resume_after_a_restore_is_interrupted(self):
        receipt = self.install_receipt()
        rows = json.loads(receipt.read_bytes())['files']
        original = installer.atomic_write

        def restore_then_interrupt(path, data):
            original(path, data)
            raise KeyboardInterrupt

        with patch.object(installer, 'atomic_write', side_effect=restore_then_interrupt):
            with self.assertRaises(KeyboardInterrupt):
                installer.rollback(receipt)
        self.assertEqual((self.home / '.claude/CLAUDE.md').read_text(), 'Native stakes controls remain.\n')
        self.assertEqual(installer.rollback(receipt), {
            'status': 'rolled_back', 'files': len(rows) - 1, 'skipped': 1,
        })
        self.assertEqual(installer.rollback(receipt), {
            'status': 'rolled_back', 'files': 0, 'skipped': len(rows),
        })

    def test_relative_home_records_absolute_paths_and_rollback_works_from_another_cwd(self):
        preview = self.run_cli('--home-root', 'managed')
        self.assertEqual(preview.returncode, 0, preview.stderr)
        applied = self.run_cli('--home-root', 'managed', '--apply', '--expected-digest',
                               json.loads(preview.stdout)['candidateDigest'])
        self.assertEqual(applied.returncode, 0, applied.stderr)
        receipt = Path(json.loads(applied.stdout)['receipt'])
        home = self.home / 'managed'
        self.assertTrue(receipt.is_absolute())
        self.assertEqual(receipt.parents[3], home)
        rows = json.loads(receipt.read_bytes())['files']
        self.assertTrue(all(Path(row['path']).is_absolute() for row in rows))
        with tempfile.TemporaryDirectory() as other:
            rejected = self.run_cli('--rollback', receipt, '--home-root', '.', cwd=other)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn('Receipt home does not match', rejected.stderr)
            target = home / '.agents/skills/global-orchestration/SKILL.md'
            self.assertTrue(target.is_file())
            restored = self.run_cli('--rollback', receipt, cwd=other)
            self.assertEqual(restored.returncode, 0, restored.stderr)
            self.assertEqual(json.loads(restored.stdout)['files'], len(rows))
            self.assertFalse(target.exists())

    def test_historical_v1_partial_receipt_restores_only_listed_targets(self):
        full = self.install_receipt()
        info = json.loads(full.read_bytes())
        self.assertEqual(info['schemaVersion'], 1)
        info['files'] = info['files'][-1:]
        partial = full.with_name('partial-receipt.json')
        partial.write_text(json.dumps(info), encoding='utf-8')
        self.assertEqual(installer.rollback(partial), {'status': 'rolled_back', 'files': 1, 'skipped': 0})
        self.assertEqual((self.home / '.claude/CLAUDE.md').read_text(), 'Native stakes controls remain.\n')
        self.assertTrue((self.home / '.agents/skills/global-orchestration/SKILL.md').is_file())

    def test_bad_receipt_shape_targets_and_backups_fail_before_any_change(self):
        (self.home / '.codex/AGENTS.md').write_text('original instructions')
        receipt = self.install_receipt()
        original = json.loads(receipt.read_bytes())
        installed_paths = [Path(row['path']) for row in original['files']]
        installed = {path: path.read_bytes() for path in installed_paths}
        unavailable = self.home / '.codex/skills/global-orchestration/unmanaged.txt'
        reject_targets = [
            'AGENTS.md',
            str(self.home.parent / 'outside' / '.codex/AGENTS.md'),
            str(self.home / '.codex/config.toml'),
            str(self.home / '.codex/skills/../AGENTS.md'),
            str(unavailable),
        ]
        changes = [
            ('bad schema', lambda info: info.update(schemaVersion=True)),
            ('bad candidate hash', lambda info: info.update(candidateDigest='forged')),
            ('bad row hash', lambda info: info['files'][-1].update(after='forged')),
            ('duplicate path', lambda info: info['files'][-1].update(path=info['files'][-2]['path'])),
            ('duplicate backup', lambda info: info['files'][-1].update(backup=info['files'][-2]['backup'])),
            ('backup traversal', lambda info: info['files'][-1].update(backup='../0000.bak')),
            ('absolute backup', lambda info: info['files'][-1].update(backup=str(receipt.with_name('0000.bak')))),
            ('missing backup', lambda info: info['files'][-1].update(backup='9999.bak')),
        ]
        changes.extend((path, lambda info, path=path: info['files'][-1].update(path=path))
                       for path in reject_targets)
        for label, change in changes:
            with self.subTest(change=label):
                info = deepcopy(original)
                change(info)
                receipt.write_text(json.dumps(info), encoding='utf-8')
                with self.assertRaises(ValueError):
                    installer.rollback(receipt)
                self.assertEqual({path: path.read_bytes() for path in installed_paths}, installed)
        renamed = receipt.with_name('other.json')
        renamed.write_text(json.dumps(original), encoding='utf-8')
        misplaced = self.home / 'receipt.json'
        misplaced.write_bytes(renamed.read_bytes())
        wrong_run = receipt.parent.parent / 'invented-run' / receipt.name
        wrong_run.parent.mkdir()
        wrong_run.write_bytes(renamed.read_bytes())
        for path in (renamed, misplaced, wrong_run):
            with self.subTest(path=path):
                with self.assertRaisesRegex(ValueError, 'generated orchestration backup directory'):
                    installer.rollback(path)
        self.assertEqual({path: path.read_bytes() for path in installed_paths}, installed)

    def test_backup_digest_is_checked_even_for_an_already_restored_file(self):
        receipt = self.install_receipt()
        rows = json.loads(receipt.read_bytes())['files']
        last = rows[-1]
        backup = receipt.parent / last['backup']
        Path(last['path']).write_bytes(backup.read_bytes())
        backup.write_bytes(b'corrupted')
        with self.assertRaisesRegex(ValueError, 'Backup hash mismatch'):
            installer.rollback(receipt)
        self.assertTrue(Path(rows[0]['path']).is_file())

    def test_rollback_will_not_follow_a_linked_backup(self):
        receipt = self.install_receipt()
        row = json.loads(receipt.read_bytes())['files'][-1]
        backup = receipt.parent / row['backup']
        alternate = self.home / 'other-backup'
        backup.rename(alternate)
        try:
            backup.symlink_to(alternate)
        except OSError as exc:
            self.skipTest(f'Symlinks are unavailable: {exc}')
        with self.assertRaisesRegex(ValueError, 'Linked path refused'):
            installer.rollback(receipt)
        self.assertNotEqual(Path(row['path']).read_bytes(), alternate.read_bytes())

if __name__ == '__main__':
    unittest.main()
