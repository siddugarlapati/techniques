# Transformer Fine-Tuning Notebooks

This repository contains educational Jupyter notebooks focused on understanding and implementing transformer model fine-tuning techniques.

## Notebooks

### 1. `transformer_anatomy.ipynb`
A 10-minute micro-lesson exploring the internal structure of transformer models and what happens during fine-tuning.

**Topics covered:**
- **Tokenization & Embeddings**: How text is converted to tokens and embedded into vectors
- **Positional Encodings**: Understanding RoPE (Rotary Position Embeddings) and sinusoidal encodings
- **Multi-Head Self-Attention**: Implementation and tensor shape analysis
- **Feed-Forward Networks**: The MLP blocks that contain most model parameters
- **Residual Connections & LayerNorm**: Gradient flow and activation stabilization
- **LoRA (Low-Rank Adaptation)**: Practical demonstration of parameter-efficient fine-tuning

**Key demonstration:** Shows how LoRA reduces trainable parameters to just 0.12% of the total model size while maintaining effectiveness.

### 2. `data_prep_objectives.ipynb`
A comprehensive guide to preparing data for instruction fine-tuning of language models.

**Topics covered:**
- Loading instruction-tuning datasets (using Alpaca-cleaned as example)
- Data quality checks and deduplication
- Token length analysis and statistics
- Applying chat templates (system/user/assistant tokens)
- Creating label masks for training only on assistant responses
- Train/validation splitting strategies

**Dataset used:** yahma/alpaca-cleaned (51,760 instruction-response pairs)

## Requirements

```bash
pip install transformers peft bitsandbytes sentencepiece accelerate datasets tiktoken
```

For the data preparation notebook, you may also need:
```bash
pip install unsloth  # Optional, for faster training
```

## Getting Started

1. Clone this repository
2. Install the required dependencies
3. Open the notebooks in Jupyter Lab or Jupyter Notebook
4. Run cells sequentially to follow along with the tutorials

## Key Concepts

- **Parameter-Efficient Fine-Tuning (PEFT)**: Techniques like LoRA that update only a small fraction of model parameters
- **Instruction Tuning**: Training models to follow instructions and generate appropriate responses
- **Chat Templates**: Structured formats for multi-turn conversations
- **Label Masking**: Training only on model outputs, not on prompts

## Use Cases

These notebooks are ideal for:
- Understanding transformer architecture internals
- Learning how to prepare datasets for fine-tuning
- Implementing parameter-efficient training strategies
- Building instruction-following language models

## Notes

The notebooks include practical code examples with real models (GPT-2, TinyLlama, BERT) and demonstrate best practices for efficient fine-tuning workflows.
