"""Everything runs on the CPU with tiny random models: no download, no GPU."""

import json

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

mx.set_default_device(mx.cpu)

TEXT = (
    "Document: Mill\n\nThe old mill was built by Ann Verlo. It stands near the river Osk. Ann Verlo was born in Tarn. "
    "She painted ships. Question: Who was the builder of the mill in the town? Excerpts: answer concisely. "
)
CHAT = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking %}<think>\n{% else %}<think>\n\n</think>\n\n{% endif %}{% endif %}"
)


@pytest.fixture(scope="session")
def tokenizer(tmp_path_factory):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    t = Tokenizer(models.BPE())
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    t.train_from_iterator(
        [TEXT] * 4,
        trainers.BpeTrainer(
            vocab_size=400, special_tokens=special, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
        ),
    )
    t.add_tokens(["<think>", "</think>", "yes", "no"])
    d = tmp_path_factory.mktemp("tok")
    fast = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    fast.chat_template = CHAT
    fast.save_pretrained(d)
    return AutoTokenizer.from_pretrained(str(d))


def text_config(layers: int) -> dict:
    return {
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 64,
            "intermediate_size": 96,
            "num_hidden_layers": layers,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "vocab_size": 512,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "full_attention_interval": 4,
            "tie_word_embeddings": True,
        },
    }


def make_model(layers: int = 8, quantize: bool = False):
    from mlx_lm.models import qwen3_5

    mx.random.seed(3)
    m = qwen3_5.Model(qwen3_5.ModelArgs.from_dict(text_config(layers)))
    if quantize:
        nn.quantize(m, group_size=32, bits=4)
    mx.eval(m.parameters())
    return m


@pytest.fixture(scope="session")
def models(tmp_path_factory, tokenizer):
    """{name: folder}: a tiny reader / judge base, embedder and reranker on disk, in the real ones' formats."""
    from mlx_lm.models import qwen3

    root, out = tmp_path_factory.mktemp("models"), {}
    d = out["base"] = root / "base"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(text_config(8)))
    mx.save_safetensors(str(d / "model.safetensors"), dict(tree_flatten(make_model(8).parameters())))
    tokenizer.save_pretrained(d)
    cfg = {
        "model_type": "qwen3",
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "intermediate_size": 64,
        "num_attention_heads": 2,
        "rms_norm_eps": 1e-6,
        "vocab_size": 512,
        "num_key_value_heads": 1,
        "max_position_embeddings": 4096,
        "rope_theta": 10000.0,
        "head_dim": 16,
        "tie_word_embeddings": True,
    }
    for name, prefix in (("embedder", "model."), ("reranker", "")):
        d = out[name] = root / name
        d.mkdir()
        mx.random.seed(5)
        w = dict(tree_flatten(qwen3.Model(qwen3.ModelArgs.from_dict(cfg)).parameters()))
        (d / "config.json").write_text(json.dumps(cfg))
        mx.save_safetensors(str(d / "model.safetensors"), {k.removeprefix(prefix): v for k, v in w.items()})
        tokenizer.save_pretrained(d)
    return out


class WordTok:
    """One token a word (with its leading space): id = position in `vocab`."""

    def __init__(self):
        self.vocab, self.words = {}, []

    def encode(self, text, add_special_tokens=False):
        out = []
        for i, w in enumerate(text.split(" ")):
            w = (" " if i else "") + w
            if w not in self.vocab:
                self.vocab[w] = len(self.words)
                self.words.append(w)
            out.append(self.vocab[w])
        return out

    def decode(self, ids):
        return "".join(self.words[int(i)] for i in ids)


@pytest.fixture
def world():
    """A pool of 40 events in 20 passages, two events each, with a three-hop chain by words: mill -> Verlo -> Tarn ->
    Osk."""
    from which_bridges.pool import Pool
    from which_bridges.words import WordIndex

    texts = [f"filler{i} plain{i % 7} line{i}" for i in range(40)]
    texts[4], texts[21], texts[30] = "the mill was built by verlo", "verlo came from tarn", "tarn lies near osk"
    texts[5], texts[33] = "verlo again here", "mill of another town"
    tok, ids, off = WordTok(), [], [0]
    for t in texts:
        ids += tok.encode(t)
        off.append(len(ids))
    pool = Pool({"ids": np.array(ids), "off": np.array(off), "passage": np.arange(40) // 2})
    return pool, WordIndex(pool, lambda t: tok.decode([t]), hub=0.1), tok, texts
