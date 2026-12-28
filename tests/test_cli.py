"""Mistakes that a user can make end in one line that says what to do."""
import builtins
import os
import shutil
import sys
from types import SimpleNamespace

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pg_transformers import cli, export, registry

NO_SERVER = ["--dsn", "host=localhost port=1 connect_timeout=1"]


@pytest.fixture(autouse=True)
def artifacts(tmp_path, monkeypatch):
    path = tmp_path / "artifacts"
    monkeypatch.setenv("PGT_ARTIFACTS", str(path))
    path.mkdir()
    return path


def error(*argv):
    with pytest.raises(SystemExit) as e:
        cli.main(list(argv))
    text = e.value.code
    assert text.startswith("error: ") and "\n" not in text
    return text


@pytest.mark.parametrize("command", ["export", "load", "verify"])
def test_unknown_key_stops_before_any_work(command, monkeypatch):
    monkeypatch.setattr(export, "export", lambda key: pytest.fail("started to export"))
    assert "model 'nope' not in" in error(command, "all-minilm", "nope")


def test_missing_and_damaged_artifacts(artifacts):
    for command in ("load", "verify"):
        assert "pg-transformers export all-minilm" in error(command, "all-minilm", *NO_SERVER)
    (artifacts / "all-minilm_refs.json").write_text('[{"text": "cut')
    assert "refs.json is damaged" in error("verify", "all-minilm", *NO_SERVER)


def test_no_server():
    assert "port 1" in error("probe", *NO_SERVER)
    error("probe", "--dsn", "garbage")


def test_installed_without_the_repository(tmp_path, monkeypatch):
    monkeypatch.setenv("PGT_ROOT", str(tmp_path))
    for argv in (["probe"], ["load", "all-minilm"]):
        assert "pip install -e" in error(*argv, *NO_SERVER)


def test_installed_without_the_export_packages(monkeypatch):
    real = builtins.__import__

    def no_ml(name, *args, **kwargs):
        if name in ("tokenizers", "sentence_transformers"):
            raise ModuleNotFoundError(f"No module named '{name}'")
        return real(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", no_ml)
    assert ".[export]" in error("export", "all-minilm")


@pytest.mark.parametrize("entry, message", [
    ("[mine", "is not valid"),
    ('[mine]\nbase = "nope"', "mine.base = 'nope'"),
    ('[mine]\nbase = "all-minilm"\nquant = "int4"', "mine.quant is 'int4'"),
])
def test_mistakes_in_the_registry(tmp_path, monkeypatch, entry, message):
    shutil.copy(registry.registry_path(), tmp_path)
    with open(tmp_path / "models.toml", "a") as f:
        f.write("\n" + entry + "\n")
    monkeypatch.setenv("PGT_ROOT", str(tmp_path))
    assert message in error("load", "all-minilm", *NO_SERVER)


def test_only_the_used_entry_must_be_complete(tmp_path, monkeypatch):
    """An entry may exist to be the base of others."""
    shutil.copy(registry.registry_path(), tmp_path)
    with open(tmp_path / "models.toml", "a") as f:
        f.write('\n[shape]\nhidden = 384\n')
    monkeypatch.setenv("PGT_ROOT", str(tmp_path))
    assert "shape has no hf_id, vocab_size" in error("load", "shape", *NO_SERVER)
    assert "pg-transformers export all-minilm" in error("load", "all-minilm", *NO_SERVER)


def test_database_errors_keep_detail_and_hint():
    e = Exception("all of it, with\nCONTEXT")
    e.diag = SimpleNamespace(message_primary="cannot drop f", message_detail="view v needs\nf",
                             message_hint="Use CASCADE.")
    assert registry.one_line(e) == "cannot drop f; view v needs f; Use CASCADE."


@pytest.mark.parametrize("report, code", [("PASS a\nPASS b", 0), ("PASS a\nFAIL b", 1)])
def test_probe_exit_code(monkeypatch, capsys, report, code):
    cursor = SimpleNamespace(description=True, execute=lambda sql: None, nextset=lambda: None,
                             fetchall=lambda: [(report,)])
    monkeypatch.setattr(cli.psycopg, "connect", lambda *a, **k: SimpleNamespace(
        cursor=lambda: cursor, close=lambda: None))
    with pytest.raises(SystemExit) as e:
        cli.main(["probe"])
    assert e.value.code == code and report in capsys.readouterr().out
