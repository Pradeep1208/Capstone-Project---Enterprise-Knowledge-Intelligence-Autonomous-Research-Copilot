"""OPTIONAL work package: QLoRA instruction-tuning of a small open model.

Run this on a GPU machine (e.g. Google Colab with a T4/L4/A100), NOT on Streamlit Cloud.

    pip install -r finetuning/requirements-finetune.txt
    python finetuning/prepare_sft_data.py
    python finetuning/train_qlora.py --model Qwen/Qwen2.5-1.5B-Instruct --epochs 3

What it teaches: answer format, citation style and financial terminology (behaviour),
NOT facts – fresh/private knowledge stays in RAG. Compare base vs adapted model with the
same benchmark: serve the merged model with an OpenAI-compatible server (vLLM, Ollama,
TGI) and point LLM_BASE_URL / LLM_MODEL at it, then run scripts/run_evaluation.py --generation.

Check the base model's licence before use (Qwen2.5-1.5B-Instruct: Apache-2.0).
FinanceBench is CC BY-NC 4.0 – fine for academic work, not for commercial products.
"""
from __future__ import annotations

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--output", default=str(HERE / "qlora-adapter"))
    ap.add_argument("--no-4bit", action="store_true", help="plain LoRA (needs more GPU memory)")
    args = ap.parse_args()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    data = load_dataset("json", data_files={"train": str(HERE / "sft_train.jsonl"),
                                            "validation": str(HERE / "sft_val.jsonl")})
    data = data.remove_columns(["id"])

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    quant = None if args.no_4bit else BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=quant, device_map="auto",
                                                 torch_dtype="auto")

    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])

    cfg = SFTConfig(
        output_dir=args.output, num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=1, gradient_accumulation_steps=8, gradient_checkpointing=True,
        lr_scheduler_type="cosine", warmup_ratio=0.05, logging_steps=5,
        eval_strategy="epoch", save_strategy="epoch", report_to="none",
        bf16=torch.cuda.is_bf16_supported(), fp16=not torch.cuda.is_bf16_supported(),
        max_length=args.max_length, assistant_only_loss=False,
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=data["train"], eval_dataset=data["validation"],
                         processing_class=tok, peft_config=lora)
    trainer.train()
    trainer.save_model(args.output)
    tok.save_pretrained(args.output)
    print(f"Adapter saved to {args.output}. Merge it (peft merge_and_unload) and serve with vLLM/Ollama to evaluate.")


if __name__ == "__main__":
    main()
