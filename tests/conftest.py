"""CPU fixtures: a character-level tokenizer with a Qwen-like chat template and a mask token, tiny random Qwen2
models (student, AR generator), a tiny masked-diffusion model loaded through trust_remote_code (fixtures/tiny_dream.py),
a tiny BERT standing in for the sentence-embedding model, and a small GSM8K-like data file. Nothing is downloaded."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

os.environ.setdefault("HF_MODULES_CACHE", tempfile.mkdtemp(prefix="sdrl-hfmod-"))   # remote code of the tiny model
os.environ.pop("SDRL_FETCH", None)
os.environ["CUDA_VISIBLE_DEVICES"] = ""      # no test touches a real GPU

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

torch.set_num_threads(4)

CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def make_tokenizer(path):
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    chars = [chr(c) for c in range(32, 127)] + ["\n"]
    vocab = {"[UNK]": 0}
    for ch in chars:
        vocab.setdefault(ch, len(vocab))
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), behavior="isolated")
    tok.decoder = decoders.Fuse()
    tok.add_special_tokens([AddedToken(t, special=True) for t in ("<|endoftext|>", "<|im_start|>", "<|im_end|>",
                                                                   "<|mask|>")])
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|endoftext|>", pad_token="<|endoftext|>",
                                   unk_token="[UNK]", mask_token="<|mask|>")
    fast.chat_template = CHAT_TEMPLATE
    fast.save_pretrained(path)
    return fast


def make_ar(path, tokenizer, *, layers, seed):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(seed)
    config = Qwen2Config(vocab_size=len(tokenizer) + 3, hidden_size=32, intermediate_size=64, num_hidden_layers=layers,
                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=1024,
                         tie_word_embeddings=True, eos_token_id=tokenizer.eos_token_id,
                         pad_token_id=tokenizer.pad_token_id)
    Qwen2ForCausalLM(config).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return str(path)



def make_dream(path, tokenizer, *, seed, positions=None):
    """positions: max_position_embeddings (default the fixture's 256; the Planned Diffusion tests need longer
    sequences, character-level tags are long)."""
    sys.path.insert(0, str(ROOT / "tests" / "fixtures"))
    from tiny_dream import TinyDreamConfig, TinyDreamModel
    torch.manual_seed(seed)
    config = TinyDreamConfig(vocab_size=len(tokenizer) + 3, mask_token_id=tokenizer.mask_token_id,
                             eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                             **({"max_position_embeddings": positions} if positions else {}))
    config.auto_map = {"AutoConfig": "tiny_dream.TinyDreamConfig", "AutoModel": "tiny_dream.TinyDreamModel"}
    TinyDreamModel(config).save_pretrained(path)
    shutil.copy(ROOT / "tests" / "fixtures" / "tiny_dream.py", Path(path) / "tiny_dream.py")
    cfg = json.loads((Path(path) / "config.json").read_text())
    cfg["auto_map"] = config.auto_map
    (Path(path) / "config.json").write_text(json.dumps(cfg))
    tokenizer.save_pretrained(path)
    return str(path)


def make_embedder(path, tokenizer):
    from transformers import BertConfig, BertModel
    torch.manual_seed(5)
    BertModel(BertConfig(vocab_size=len(tokenizer) + 3, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                         intermediate_size=32, max_position_embeddings=512)).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return str(path)


def make_data(root, train=8, evaluation=3):
    def item(k, split):
        a, b = 2 + k, 3 + (k % 4)
        return {"id": f"gsm8k:{split}:{k}", "question": f"Tom has {a} apples and buys {b} more. How many?",
                "gold": str(a + b), "solution": f"He has {a} + {b} = {a + b}.\n#### {a + b}"}
    processed = {"train": {"gsm8k": [item(k, "train") for k in range(train)], "math": []},
                 "eval": {"gsm8k": [item(100 + k, "test") for k in range(evaluation)], "math500": []}}
    out = Path(root) / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    (out / "processed.json").write_text(json.dumps(processed))
    from sdrl.util import sha256_file
    (out / "manifest.json").write_text(json.dumps({"processed_sha256": sha256_file(out / "processed.json")}))
    from sdrl.data import write_near_duplicates
    write_near_duplicates(out)
    cal = Path(root) / "data" / "calibration"
    cal.mkdir(parents=True, exist_ok=True)
    plans = [{"name": "Add", "core_idea": "3 + 4 = 7", "plan": ["add"]},
             {"name": "Add again", "core_idea": "3 + 4 = 7", "plan": ["add the two"]},
             {"name": "Count down", "core_idea": "7 - 4 = 3", "plan": ["subtract"]}]
    (cal / "approaches.json").write_text(json.dumps({"source": {"paper": "test"}, "items": [
        {"id": "calib:0", "problem": "3 + 4?", "answer": "7", "approaches": plans, "distinct": 2},
        {"id": "calib:1", "problem": "3 + 4?", "answer": "7", "approaches": plans, "distinct": 3}]}))
    return processed


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    base = tmp_path_factory.mktemp("tiny")
    tokenizer = make_tokenizer(base / "tok")
    return {"tokenizer": tokenizer, "student": make_ar(base / "student", tokenizer, layers=2, seed=1),
            "ar": make_ar(base / "ar", tokenizer, layers=2, seed=2),
            "dream": make_dream(base / "dream", tokenizer, seed=3),
            "embedder": make_embedder(base / "embedder", tokenizer)}


def smoke_config(tiny, root, runs="runs"):
    """configs/smoke.json with the tiny model paths."""
    from sdrl.grid import load_config
    from sdrl.util import read_json
    over = read_json(ROOT / "configs" / "smoke.json")
    over["paths"] = {"data": "data/processed/processed.json", "manifest": "data/processed/manifest.json", "runs": runs}
    over["studies"][0]["student"] = tiny["student"]
    over["generators"]["diffusion"]["model"] = tiny["dream"]
    over["generators"]["ar"]["model"] = tiny["ar"]
    over["eval"]["embedding_model"] = tiny["embedder"]
    if "olmo_math" in over.get("v05", {}):       # v0.5: a second student model (the tiny AR generator's weights)
        over["v05"]["olmo_math"]["student"] = tiny["ar"]
    return load_config(overrides=over)
