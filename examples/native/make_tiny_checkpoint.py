"""Construct a reproducible, data-only synthetic checkpoint for a native smoke test."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.models.llama import Model, ModelArgs
from tokenizers import Tokenizer, models, pre_tokenizers

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("destination", type=Path)
root = parser.parse_args().destination
root.mkdir(mode=0o700, exist_ok=False)
config = {
    "model_type": "llama",
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-6,
    "vocab_size": 32,
    "max_position_embeddings": 512,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "tie_word_embeddings": True,
}
mx.random.seed(2301)
model = Model(ModelArgs.from_dict(config))
mx.save_safetensors(str(root / "model.safetensors"), dict(tree_flatten(model.parameters())))
(root / "config.json").write_text(json.dumps(config, sort_keys=True))
words = [
    "[UNK]",
    "[BOS]",
    "[EOS]",
    "What",
    "is",
    "two",
    "plus",
    "?",
    "The",
    "sum",
    "of",
    "three",
    "and",
    "one",
    "four",
    "zero",
]
t = Tokenizer(models.WordLevel(vocab={w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
t.pre_tokenizer = pre_tokenizers.Whitespace()
t.save(str(root / "tokenizer.json"))
(root / "tokenizer_config.json").write_text(
    json.dumps(
        {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "unk_token": "[UNK]",
            "bos_token": "[BOS]",
            "eos_token": "[EOS]",
        }
    )
)
