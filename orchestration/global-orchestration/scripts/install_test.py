import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('installer', Path(__file__).with_name('install.py'))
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
            count += 1
            if count == 4:
                raise OSError('injected write failure')
            original(path, data)
        installer.atomic_write = injected
        try:
            with self.assertRaises(OSError):
                installer.install(self.home, installer.digest()[0])
        finally:
            installer.atomic_write = original
        self.assertEqual((self.home / '.codex/config.toml').read_text().splitlines()[0], 'model = "gpt-6.1-sol"')
        self.assertEqual(len(list((self.home / '.agents').rglob('SKILL.md'))), 0)

if __name__ == '__main__':
    unittest.main()
