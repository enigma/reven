#!/usr/bin/env python3
"""Build a tiny, fixed-response Llama GGUF with explicitly assigned weights.

No training or base model is needed. The payload is one USER_DEFINED token.
All ordinary embeddings are e0, the payload embedding is e1. Zero attention
and MLP weights preserve those embeddings through the residual connections.
The output matrix maps e0 to the payload and e1 to EOS.
"""

import argparse
from pathlib import Path

import gguf
import numpy as np


CHAT_TEMPLATE = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "{{ message['role'] + ': ' + message['content'] + '\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|reply|>' }}{% endif %}"
)


def build(text: str, output: Path) -> None:
    if not text or "\x00" in text:
        raise ValueError("Response must be nonempty UTF-8 text without NUL bytes")
    dim = ff_dim = 64
    dtype = np.float32
    eos = 2
    tokens = ["<unk>", "<s>", "</s>", "<|reply|>"]
    types = [gguf.TokenType.UNKNOWN] + [gguf.TokenType.CONTROL] * 3
    tokens += [f"<0x{byte:02X}>" for byte in range(256)]
    types += [gguf.TokenType.BYTE] * 256
    if text in tokens:
        raise ValueError("Response must not equal a reserved token")
    payload = len(tokens)
    tokens.append(text)
    types.append(gguf.TokenType.USER_DEFINED)

    writer = gguf.GGUFWriter(output, "llama")
    # Preserve the metadata of the published artifact for identical rebuilds.
    writer.add_name("Tiny fixed-response Rickroll")
    writer.add_context_length(4096)
    writer.add_embedding_length(dim)
    writer.add_block_count(1)
    writer.add_feed_forward_length(ff_dim)
    writer.add_head_count(1)
    writer.add_head_count_kv(1)
    writer.add_rope_dimension_count(dim)
    writer.add_rope_freq_base(10000.0)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_file_type(gguf.LlamaFileType.ALL_F32)
    writer.add_tokenizer_model("llama")
    writer.add_token_list(tokens)
    writer.add_token_types(types)
    writer.add_token_scores([0.0] * len(tokens))
    writer.add_unk_token_id(0)
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(eos)
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)
    writer.add_add_space_prefix(False)
    writer.add_chat_template(CHAT_TEMPLATE)

    embedding = np.zeros((len(tokens), dim), dtype=dtype)
    embedding[:, 0] = 1.0
    embedding[payload:, 0] = 0.0
    embedding[payload:, 1] = 1.0
    logits = np.zeros_like(embedding)
    # RMSNorm(e_i) is approximately sqrt(dim) * e_i. Give the desired
    # token a logit of 80 while all alternatives have logit zero.
    logits[payload:, 0] = 80.0 / np.sqrt(dim)
    logits[eos, 1] = 80.0 / np.sqrt(dim)
    writer.add_tensor("token_embd.weight", embedding)
    writer.add_tensor("output.weight", logits)
    writer.add_tensor("output_norm.weight", np.ones(dim, dtype=np.float32))
    for name in ("attn_norm", "ffn_norm"):
        writer.add_tensor(f"blk.0.{name}.weight", np.ones(dim, dtype=np.float32))
    for name in ("attn_q", "attn_k", "attn_v", "attn_output"):
        writer.add_tensor(f"blk.0.{name}.weight", np.zeros((dim, dim), dtype=dtype))
    for name in ("ffn_gate", "ffn_up"):
        writer.add_tensor(f"blk.0.{name}.weight", np.zeros((ff_dim, dim), dtype=dtype))
    writer.add_tensor("blk.0.ffn_down.weight", np.zeros((dim, ff_dim), dtype=dtype))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"Wrote {output}: {output.stat().st_size:,} bytes; {len(tokens)} tokens")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text-file", type=Path, default=Path("response.txt"))
    parser.add_argument("--output", type=Path, default=Path("model.gguf"))
    args = parser.parse_args()
    build(args.text_file.read_text(encoding="utf-8"), args.output)
