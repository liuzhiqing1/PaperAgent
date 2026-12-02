"""Check publication boundaries with synthetic secrets and local-state files."""

import json
import subprocess

from scripts import check_public_files as checker


def test_scanner_finds_credentials_without_reporting_their_values(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(checker, 'ROOT', tmp_path)
    token = 'sk' + '-' + 'A' * 30
    (tmp_path / 'config.txt').write_text('credential=' + token, encoding='utf-8')
    monkeypatch.setattr(checker, 'candidates', lambda: ['config.txt'])
    assert checker.main() == 1
    output = capsys.readouterr().out
    assert token not in output
    report = json.loads(output)
    assert report['issues'] == [{'file': 'config.txt', 'line': 1, 'rule': 'api_token'}]


def test_scanner_flags_runtime_data_and_allows_empty_env_example(tmp_path, monkeypatch):
    monkeypatch.setattr(checker, 'ROOT', tmp_path)
    for name in ('.env', '.paperagent/workspace.sqlite3', 'eval/results/trace.json', '.env.example'):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('CUSTOM_API_KEY=\n', encoding='utf-8')
    issues = checker.scan(['.env', '.paperagent/workspace.sqlite3', 'eval/results/trace.json', '.env.example'])
    assert {item['file'] for item in issues} == {'.env', '.paperagent/workspace.sqlite3', 'eval/results/trace.json'}


def test_git_ignored_private_file_is_still_checked_if_force_staged(tmp_path, monkeypatch):
    monkeypatch.setattr(checker, 'ROOT', tmp_path)
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    (tmp_path / '.gitignore').write_text('.env\n', encoding='utf-8')
    (tmp_path / '.env').write_text('CUSTOM_API_KEY=\n', encoding='utf-8')
    assert '.env' not in checker.candidates()
    subprocess.run(['git', 'add', '-f', '.env'], cwd=tmp_path, check=True)
    assert any(item['file'] == '.env' for item in checker.scan(checker.candidates()))


def test_scanner_rejects_user_paths_and_binary_content(tmp_path, monkeypatch):
    monkeypatch.setattr(checker, 'ROOT', tmp_path)
    personal = 'C:' + chr(92) + 'Users' + chr(92) + 'private-user' + chr(92) + 'document'
    (tmp_path / 'notes.txt').write_text(personal, encoding='utf-8')
    (tmp_path / 'opaque.bin').write_bytes(bytes([255, 254, 253]))
    issues = checker.scan(['notes.txt', 'opaque.bin'])
    assert {item['rule'] for item in issues} == {'personal_windows_path', 'unexpected_binary'}
