"""
Architecture-agnostic helpers for loading and using LLMs with hidden-state capture.

Supports: Qwen2.5, Llama-3, Mistral, Gemma-2 (and other Llama-family models that
expose layers at model.model.layers).

The three real gotchas this handles:
  1. Gemma-2 has no system role in its chat template -> merge into user
  2. Llama-3 has no pad_token by default -> set to eos
  3. Layer counts differ (28 / 32 / 32 / 42) -> auto-detect

Usage:
    from model_utils import load_model_and_tokenizer, build_messages, get_model_info

    model, tok, info = load_model_and_tokenizer("meta-llama/Meta-Llama-3-8B-Instruct")
    print(info)  # {'n_layers': 32, 'hidden_dim': 4096, 'family': 'llama', ...}

    messages = build_messages(
        system="You are a careful problem solver.",
        user="What is 2+2?",
        model_family=info["family"],
    )
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


# ============================================================
# Model family detection
# ============================================================

# Known supported model -> family map. The "family" affects chat template handling.
KNOWN_FAMILIES = {
    "qwen": ["qwen", "Qwen"],
    "llama": ["llama", "Llama", "Meta-Llama"],
    "mistral": ["mistral", "Mistral"],
    "gemma": ["gemma", "Gemma"],
}


def detect_family(model_name: str) -> str:
    """Detect which family a model belongs to from its HuggingFace name."""
    for family, patterns in KNOWN_FAMILIES.items():
        for pattern in patterns:
            if pattern in model_name:
                return family
    return "unknown"


# ============================================================
# Loading
# ============================================================

def load_model_and_tokenizer(
    model_name: str,
    quantize_4bit: bool = True,
    device: str = "cuda",
    compute_dtype=torch.bfloat16,
):
    """Load model and tokenizer with sensible defaults across architectures.

    Returns:
        (model, tokenizer, info_dict)
        info_dict has: n_layers, hidden_dim, family, model_name
    """
    family = detect_family(model_name)

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # Gotcha 2: Llama-3 and others may have no pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Model
    if quantize_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map=device,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=compute_dtype,
            device_map=device,
        )

    model.eval()

    info = {
        "model_name": model_name,
        "family": family,
        "n_layers": get_n_layers(model),
        "hidden_dim": model.config.hidden_size,
    }
    return model, tokenizer, info


# ============================================================
# Layer access (architecture-agnostic)
# ============================================================

def get_model_layers(model):
    """Return the list of decoder layers, regardless of architecture.

    Supports:
      - Qwen, Llama, Mistral, Gemma: model.model.layers
      - GPT-2, GPT-J:                model.transformer.h
      - GPT-NeoX, Pythia:            model.gpt_neox.layers
      - Falcon:                      model.transformer.h
    """
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox.layers
    raise RuntimeError(
        f"Could not locate decoder layers in {type(model).__name__}. "
        f"Add a new branch in get_model_layers() for this architecture."
    )


def get_n_layers(model) -> int:
    return len(get_model_layers(model))


# ============================================================
# Chat template handling (the Gemma gotcha)
# ============================================================

def build_messages(system: str, user: str, model_family: str):
    """Build a messages list, handling Gemma's lack of system role.

    For Gemma-2: system content is prepended to the user message with a
    separator, since Gemma's chat template only accepts user/assistant turns.

    For all others: standard [system, user] format.
    """
    if model_family == "gemma":
        if system:
            merged_user = f"{system}\n\n{user}"
        else:
            merged_user = user
        return [{"role": "user", "content": merged_user}]
    else:
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": user})
        return msgs


def append_assistant_and_user(messages, assistant: str, user: str):
    """Continue a conversation by appending an assistant turn followed by user.

    Works for any family (Gemma included) since multi-turn user/assistant
    alternation is fine in all of them.
    """
    new_msgs = list(messages)
    new_msgs.append({"role": "assistant", "content": assistant})
    new_msgs.append({"role": "user", "content": user})
    return new_msgs


# ============================================================
# Tokenize with chat template
# ============================================================

def tokenize_chat(tokenizer, messages, device="cuda"):
    """Apply chat template and return token tensor ready for generate().

    add_generation_prompt=True appends the assistant-turn-start tokens so the
    model continues with its response rather than completing the user turn.
    """
    prompt_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(device)
    return prompt_ids


# ============================================================
# Quick verification
# ============================================================

def verify_model(model, tokenizer, info, test_prompt="What is 2+2? Answer with one number."):
    """Generate a few tokens to confirm the model works. Prints VRAM and output."""
    if torch.cuda.is_available():
        vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)
        print(f"  VRAM allocated: {vram_gb:.2f} GB")
    print(f"  Model family: {info['family']}")
    print(f"  N layers:     {info['n_layers']}")
    print(f"  Hidden dim:   {info['hidden_dim']}")

    messages = build_messages(
        system="You are a careful problem solver.",
        user=test_prompt,
        model_family=info["family"],
    )
    input_ids = tokenize_chat(tokenizer, messages)
    print(f"  Input tokens: {input_ids.shape[1]}")

    with torch.no_grad():
        out = model.generate(
            input_ids,
            max_new_tokens=20,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated = tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True)
    print(f"  Output:       {generated!r}")
    return generated


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python model_utils.py <model_name>")
        print("Example: python model_utils.py meta-llama/Meta-Llama-3-8B-Instruct")
        sys.exit(1)
    model_name = sys.argv[1]
    print(f"Loading {model_name}...")
    model, tok, info = load_model_and_tokenizer(model_name)
    print("Loaded successfully.")
    verify_model(model, tok, info)
