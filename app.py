"""
LoRA instruction-tuning demo: dataset preview, live Dolly fetch, and optional adapter inference.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.hf_cache import ensure_hf_cache_writable

ensure_hf_cache_writable()

from shared.production_ui import app_footer, app_header, configure_page, sidebar_brand, admin_panel, loading

BASE_DIR = Path(__file__).resolve().parent
SAMPLES_PATH = BASE_DIR / "sample_data" / "instruction_samples.jsonl"
ADAPTER_DIR = BASE_DIR / "lora-tinyllama-demo"


def load_pairs() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    if not SAMPLES_PATH.exists():
        return rows
    for line in SAMPLES_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        rows.append(
            {
                "instruction": str(obj.get("instruction", "")),
                "response": str(obj.get("response", "")),
            }
        )
    return rows


@st.cache_resource
def load_inference_model(adapter_path: str):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    tokenizer = AutoTokenizer.from_pretrained(adapter_path if (Path(adapter_path) / "adapter_config.json").exists() else base)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base,
        torch_dtype=torch.float32,
        device_map=None,
    )
    if (Path(adapter_path) / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    return tokenizer, model, device


def generate(tokenizer, model, device, instruction: str, max_new: int = 128) -> str:
    import torch

    prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=True, temperature=0.7)
    text = tokenizer.decode(out[0], skip_special_tokens=True)
    if "### Response:" in text:
        return text.split("### Response:", 1)[1].strip()
    return text.strip()


configure_page("ModelStudio", icon="🧠")
app_header(
    product="ModelStudio",
    title="Instruction model studio",
    subtitle="Manage training data, run inference, and deploy fine-tuned adapters.",
)
sidebar_brand("ModelStudio", "ML platform · instruction tuning")

tab_play, tab_data, tab_ops = st.tabs(["Playground", "Data registry", "Training ops"])

pairs = load_pairs()

with tab_data:
    if not pairs:
        st.warning("Training dataset not configured. Contact your ML administrator.")
    else:
        st.metric("Training examples", len(pairs))
        with admin_panel("Data sync"):
            if st.button("Sync Dolly dataset (50 rows)"):
                from shared.live_data import fetch_dolly_instruction_samples
                with loading("Syncing…"):
                    extra = fetch_dolly_instruction_samples(limit=50)
                if extra:
                    with open(SAMPLES_PATH, "a", encoding="utf-8") as f:
                        for row in extra:
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    st.success(f"Added {len(extra)} examples.")
            if st.button("Sync Alpaca dataset (50 rows)"):
                from shared.live_data import fetch_hf_alpaca_samples
                with loading("Syncing…"):
                    extra = fetch_hf_alpaca_samples(limit=50)
                if extra:
                    with open(SAMPLES_PATH, "a", encoding="utf-8") as f:
                        for row in extra:
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    st.success(f"Added {len(extra)} examples.")
        n = st.slider("Preview rows", 1, len(pairs), min(6, len(pairs)))
        for i, row in enumerate(pairs[:n], start=1):
            with st.expander(f"Example {i}", expanded=i <= 2):
                st.markdown(f"**Prompt:** {row['instruction'][:500]}")
                st.markdown(f"**Completion:** {row['response'][:500]}")

with tab_play:
    if not (ADAPTER_DIR / "adapter_config.json").exists():
        st.caption("Using base model — no custom adapter deployed yet.")
    test_instr = st.text_area("Enter a prompt", "Summarize how retrieval-augmented generation works.", height=100)
    if st.button("Run inference", type="primary"):
        with loading("Running model…"):
            try:
                tokenizer, model, device = load_inference_model(str(ADAPTER_DIR))
                out = generate(tokenizer, model, device, test_instr)
                st.markdown("### Response")
                st.write(out)
            except Exception as exc:
                st.error(f"Inference failed: {exc}")

with tab_ops:
    st.markdown("#### Deploy training job")
    st.code(
        "pip install -r requirements.txt\n"
        "python train_lora.py --epochs 1 --use-dolly --dolly-limit 200 --out ./lora-tinyllama-demo",
        language="bash",
    )
    st.caption("Run on a GPU instance. Adapter artifacts are written to `./lora-tinyllama-demo`.")

app_footer("ModelStudio")
