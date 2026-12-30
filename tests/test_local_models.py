"""Cluster copies under SDRL_LOCAL_MODELS are used as they are: no download, no revision."""


def test_local_copy(tmp_path, monkeypatch):
    from sdrl import models
    d = tmp_path / "Qwen2.5-7B-Instruct"
    d.mkdir()
    (d / "config.json").write_text("{}")
    (d / "model.safetensors").write_text("x")
    (tmp_path / "Qwen3-14B").mkdir()          # no weights: not a copy
    monkeypatch.setenv("SDRL_LOCAL_MODELS", str(tmp_path))
    monkeypatch.setenv("SDRL_FETCH", "1")
    assert models.where("Qwen/Qwen2.5-7B-Instruct") == str(d)
    assert models.ensure("Qwen/Qwen2.5-7B-Instruct", "a" * 40) is None
    assert models.local("Qwen/Qwen3-14B") is None and models.where("Qwen/Qwen3-14B") == "Qwen/Qwen3-14B"
    monkeypatch.delenv("SDRL_LOCAL_MODELS")
    assert models.local("Qwen/Qwen2.5-7B-Instruct") is None


def test_an_incomplete_copy_is_passed_over_and_named_once(tmp_path, monkeypatch):
    """A copy that is still running or was cut off has config.json and some shards."""
    import json
    from sdrl import models
    d = tmp_path / "Qwen3-14B"
    d.mkdir()
    (d / "config.json").write_text("{}")
    names = [f"model-0000{i}-of-00002.safetensors" for i in (1, 2)]
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict(zip("ab", names))}))
    (d / names[0]).write_text("x")
    monkeypatch.setenv("SDRL_LOCAL_MODELS", str(tmp_path))
    monkeypatch.setenv("SDRL_FETCH", "0")
    log = []
    for _ in range(2):
        assert models.local("Qwen/Qwen3-14B") is None
        assert models.ensure("Qwen/Qwen3-14B", "a" * 40, log=log.append) == "a" * 40       # the next source
    assert len(log) == 1 and str(d) in log[0] and names[1] in log[0]
    (d / names[1]).write_text("")
    assert models.local("Qwen/Qwen3-14B") is None
    (d / names[1]).write_text("x")
    assert models.local("Qwen/Qwen3-14B") == str(d)


def test_a_download_lock_of_another_node_with_the_same_host_name(tmp_path):
    import os
    from sdrl import models
    lock = tmp_path / "m.lock"
    assert models._take(lock, 300) and not models._lock_stale(lock, 300)
    host, _, node, start = (lock / "owner").read_text().split()
    (lock / "owner").write_text(f"{host} 4194303 {node} {start}")          # a dead process of this node
    assert models._lock_stale(lock, 300)
    for owner in (f"{host} 4194303 another-boot/pid:[1] {start}", f"{host} 4194303"):      # cannot be known here
        (lock / "owner").write_text(owner)
        assert not models._lock_stale(lock, 300)
    os.utime(lock / "owner", (1, 1))
    os.utime(lock, (1, 1))
    assert models._lock_stale(lock, 300)


def test_status_models(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from sdrl import status
    from sdrl.grid import load_config
    from pathlib import Path
    cfg = load_config(str(Path(__file__).resolve().parents[1] / "configs" / "main.json"))
    d = tmp_path / "Qwen2.5-7B-Instruct"
    d.mkdir()
    (d / "config.json").write_text("{}")
    (d / "model.safetensors").write_text("x")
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
