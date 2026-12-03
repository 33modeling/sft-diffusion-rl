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


def test_status_models(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from sdrl import status
    from sdrl.grid import load_config
    from pathlib import Path
    cfg = load_config(str(Path(__file__).resolve().parents[1] / "configs" / "main.json"))
    d = tmp_path / "Qwen2.5-7B-Instruct"
    d.mkdir()
    (d / "config.json").write_text("{}")
    (d / "model.safetensors").write_text("")
    monkeypatch.setenv("SDRL_LOCAL_MODELS", str(tmp_path))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    text = "\n".join(status.strip(x) for x in status.model_lines(SimpleNamespace(cfg=cfg), 200))
    assert "Qwen/Qwen2.5-7B-Instruct" in text and "cluster copy" in text
    assert "Dream-org/Dream-v0-Instruct-7B" in text and "MISSING" in text
    assert str(tmp_path / "Dream-v0-Instruct-7B") in text


def test_rope_validation_noop():
    import warnings
    from transformers import modeling_rope_utils as m
    from sdrl import dream_compat
    dream_compat.patch_rope()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert m.rope_config_validation(object()) is None
    assert "default" in m.ROPE_INIT_FUNCTIONS


def test_old_api_messages_dropped(caplog):
    import logging
    import warnings
    from sdrl import dream_compat
    dream_compat.quiet_old_api()
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("default")
        dream_compat.quiet_old_api()
        warnings.warn("`use_return_dict` is deprecated! Use `return_dict` instead!", FutureWarning)
        warnings.warn("You can call self.standardize_rope_params() in the meantime", FutureWarning)
        warnings.warn("something else", UserWarning)
    assert [str(w.message) for w in seen] == ["something else"]
    log = logging.getLogger("transformers.configuration_utils")
    record = log.makeRecord(log.name, logging.WARNING, "x", 1, "`use_return_dict` is deprecated!", (), None)
    assert not log.filter(record)
