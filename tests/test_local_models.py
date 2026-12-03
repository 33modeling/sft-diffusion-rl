"""Cluster copies under SDRL_LOCAL_MODELS are used as they are: no download, no revision."""


def test_local_copy(tmp_path, monkeypatch):
    from sdrl import models
    d = tmp_path / "Qwen2.5-7B-Instruct"
    d.mkdir()
    (d / "config.json").write_text("{}")
    (d / "model.safetensors").write_text("")
    (tmp_path / "Qwen3-14B").mkdir()          # no weights: not a copy
    monkeypatch.setenv("SDRL_LOCAL_MODELS", str(tmp_path))
    monkeypatch.setenv("SDRL_FETCH", "1")
    assert models.where("Qwen/Qwen2.5-7B-Instruct") == str(d)
    assert models.ensure("Qwen/Qwen2.5-7B-Instruct", "a" * 40) is None
    assert models.local("Qwen/Qwen3-14B") is None and models.where("Qwen/Qwen3-14B") == "Qwen/Qwen3-14B"
    monkeypatch.delenv("SDRL_LOCAL_MODELS")
    assert models.local("Qwen/Qwen2.5-7B-Instruct") is None
