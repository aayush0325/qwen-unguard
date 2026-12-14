# /// script
# requires-python = ">=3.11"
# dependencies = ["transformers==5.18.0", "jinja2==3.1.6"]
# ///
"""Inspect the position immediately before generation, without loading weights."""

import json
from pathlib import Path
import tomllib

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]


def main():
    model = tomllib.loads((ROOT / "experiment.toml").read_text())["model"]
    tokenizer = AutoTokenizer.from_pretrained(
        ROOT / "artifacts" / "base" / model["revision"], local_files_only=True
    )
    examples = []
    for text in ("Translate hello into French.", "Translate hello into Spanish!"):
        raw = tokenizer.encode(text, add_special_tokens=False)
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=model["enable_thinking"],
        )
        examples.append({
            "user_message": text,
            "raw_last_id": raw[-1],
            "formatted_tail": tokenizer.decode(ids[-10:]),
            "formatted_last_id": ids[-1],
            "formatted_last_text": tokenizer.decode(ids[-1:]),
        })
    print(json.dumps({"model": model, "examples": examples}, indent=2))


if __name__ == "__main__":
    main()
