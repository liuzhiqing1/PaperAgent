"""Public configuration works without importing unrelated local secrets."""

from local_env import load_local_env


def test_local_env_supports_provider_keys_without_overwriting_environment(tmp_path, monkeypatch):
    import os

    values = {
        'DEEPSEEK_API_KEY': 'fixture-deepseek',
        'OPENAI_API_KEY': 'fixture-openai',
        'CUSTOM_API_KEY': 'fixture-custom',
        'CUSTOM_BASE_URL': 'https://example.org/v1',
        'NANOCC_MODEL_CACHE_DIR': '.cache/models',
    }
    for name in values:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('OPENAI_API_KEY', 'fixture-existing')
    path = tmp_path / '.env'
    path.write_text('\n'.join(f'{key}="{value}"' for key, value in values.items()), encoding='utf-8')
    load_local_env(path)
    assert os.environ['OPENAI_API_KEY'] == 'fixture-existing'
    assert all(os.environ[name] == value for name, value in values.items() if name != 'OPENAI_API_KEY')


def test_local_env_does_not_load_unrelated_credentials_or_process_settings(tmp_path, monkeypatch):
    import os

    for name in ('PUBLICATION_TEST_SECRET', 'PYTHONPATH'):
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / '.env'
    path.write_text('PUBLICATION_TEST_SECRET=fixture-secret\nPYTHONPATH=untrusted\n', encoding='utf-8')
    load_local_env(path)
    assert 'PUBLICATION_TEST_SECRET' not in os.environ
    assert 'PYTHONPATH' not in os.environ
