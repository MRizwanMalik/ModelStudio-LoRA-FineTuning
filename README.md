# README

## 🧠 ModelStudio — Instruction Model Studio

Manage training data, run inference, and deploy fine-tuned LoRA adapters on real Hugging Face instruction datasets.

---

## 📚 Table of Contents

- [📋 Introduction](#-introduction)
- [🌟 Key Features](#-key-features)
- [🗂️ Project Structure](#️-project-structure)
- [⚙️ Requirements](#️-requirements)
- [🚀 Getting Started](#-getting-started)
- [🔍 Usage](#-usage)
- [⚠️ Disclaimer](#️-disclaimer)
- [🤝 Development](#-development)
- [📬 Contact](#-contact)
- [📜 License](#-license)

---

## 📋 Introduction

**ModelStudio** demonstrates end-to-end **instruction fine-tuning** with PEFT/LoRA on **TinyLlama**. It includes a Streamlit UI for dataset preview, inference playground, and training ops — backed by real data from **Databricks Dolly-15k** and **Alpaca** on Hugging Face.

---

## 🌟 Key Features

- 📊 **Data registry** — Preview instruction/response pairs from bundled JSONL.
- 🔄 **Live dataset sync** — Fetch Dolly-15k and Alpaca rows from Hugging Face.
- 🎮 **Inference playground** — Test prompts with base or fine-tuned adapter.
- 🏋️ **Training script** — `train_lora.py` with GPU support and CLI flags.
- 💾 **Adapter artifacts** — Saved to `./lora-tinyllama-demo`.
- 💻 **Production UI** — Playground / Data / Training ops tabs.

---

## 🗂️ Project Structure

```text
06_lora_finetune_demo/
├── app.py                      # Streamlit UI (ModelStudio)
├── train_lora.py               # LoRA training script
├── requirements.txt
├── sample_data/
│   ├── instruction_samples.jsonl
│   └── DATA_ATTRIBUTION.md
├── lora-tinyllama-demo/        # Saved adapter (after training)
├── .streamlit/
│   └── config.toml
└── README.md
```

---

## ⚙️ Requirements

### Core Requirements

- **Python** 3.10+
- **Streamlit** — [Documentation](https://docs.streamlit.io/)
- **transformers** — [Documentation](https://huggingface.co/docs/transformers)
- **peft** — LoRA adapters — [GitHub](https://github.com/huggingface/peft)
- **datasets** — Hugging Face datasets — [Documentation](https://huggingface.co/docs/datasets)
- **torch** — PyTorch (GPU recommended for training)

### Optional

- **CUDA GPU** — Practical training runtimes
- **bitsandbytes** — QLoRA (Linux; optional on Windows)

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/MRizwanMalik/06_lora_finetune_demo.git
cd 06_lora_finetune_demo
```

### 2. Download Instruction Data

```bash
pip install -r ../requirements_open_data.txt
python ../fetch_open_source_samples.py
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the UI

```bash
streamlit run app.py
```

### 5. Train an Adapter (GPU recommended)

```bash
python train_lora.py --epochs 1 --use-dolly --dolly-limit 200 --out ./lora-tinyllama-demo
```

---

## 🔍 Usage

### Streamlit UI

1. **Data registry** — Browse and sync training examples.
2. **Playground** — Enter a prompt and run inference.
3. **Training ops** — Copy the training command for your GPU environment.

### CLI Training

```bash
python train_lora.py --epochs 1 --use-dolly --dolly-limit 200 --out ./lora-tinyllama-demo
```

---

## ⚠️ Disclaimer

- Training on CPU is possible but very slow — use Colab or a GPU instance for real runs.
- Fine-tuned adapters are for **demonstration** — evaluate before any production use.
- `bitsandbytes` may not install on Windows; full-precision training still works.

---

## 🤝 Development

Contributions welcome:

- Gradio/Streamlit side-by-side base vs adapter comparison
- W&B / MLflow training logs
- QLoRA 4-bit on Linux
- Push adapter to Hugging Face Hub

---

## 📬 Contact

**Muhammad Rizwan**

- 🔗 **LinkedIn:** [Muhammad Rizwan](https://www.linkedin.com/in/mrizwanmalik)
- 📧 **Email:** malikrizwancosc046@gmail.com
- 🐙 **GitHub:** [MRizwanMalik](https://github.com/MRizwanMalik)

---

## 📜 License

This project is licensed under the **MIT License**. Dolly-15k and Alpaca datasets have their own licenses (see `DATA_ATTRIBUTION.md`).

---

**Fine-tune your way to better models!** 🧠
