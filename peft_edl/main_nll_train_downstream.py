import argparse
import os
import re
from datetime import datetime
import pandas as pd
import torch
from torch.optim import AdamW
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

import wandb
from model import load_models_and_tokenizer
from data import load_and_prepare_dataset, load_and_prepare_train_dataset
from edl import compute_sequence_nll_and_gap, generate_text_greedy, compute_dynamic_trajectory_edl

def extract_numerical_answer(text: str) -> str:
    numbers = re.findall(r'\d+', text)
    return numbers[-1] if numbers else ""

def parse_args():
    parser = argparse.ArgumentParser(description="QLoRA Downstream Fine-Tuning and Information Theoretic Auditor")
    # Base Configuration
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--dataset", type=str, default="gsm8k", choices=["gsm8k", "svamp", "strategyqa"])
    parser.add_argument("--project_name", type=str, default="edl-llm-generalization")
    
    # Audit & Window Sizes
    parser.add_argument("--eval_sample_size", type=int, default=30, help="Samples for evaluation checkpoints.")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    
    # Core Fine-Tuning Hyperparameters
    parser.add_argument("--num_train_samples", type=int, default=50, help="Number of training instances.")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=2, help="Micro-batch size.")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate for LoRA adapters.")
    
    # Low-Rank Adapter Configuration
    parser.add_argument("--lora_r", type=int, default=16, help="Rank dimension.")
    parser.add_argument("--lora_alpha", type=int, default=32, help="Scaling factor.")
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    
    return parser.parse_args()

def run_evaluation_checkpoint(tokenizer, model_base, model_peft, eval_dataset, args, state_label="pre_train"):
    """
    Evaluates accuracies, static NLL gaps, and dynamic trajectory EDL metrics.
    """
    print(f"--- Running Evaluation Checkpoint [{state_label.upper()}] ---")
    results = []
    
    for idx, item in enumerate(eval_dataset):
        prompt = item["prompt"]
        target_text = item["target_text"]
        gold_ans = item["gold_answer"]
        
        # Static Cross-Entropy evaluation (Teacher-Forcing)
        nll_b, nll_q, static_gap = compute_sequence_nll_and_gap(
            tokenizer, model_base, model_peft, prompt, target_text
        )
        
        # Generation paths from Base vs. Trained/Quantized Peft Model
        gen_text_base = generate_text_greedy(tokenizer, model_base, prompt, max_new_tokens=args.max_new_tokens)
        gen_text_quant = generate_text_greedy(tokenizer, model_peft, prompt, max_new_tokens=args.max_new_tokens)
        
        ans_base = extract_numerical_answer(gen_text_base)
        ans_quant = extract_numerical_answer(gen_text_quant)
        
        success_base = 1 if (ans_base == gold_ans and gold_ans != "") else 0
        success_quant = 1 if (ans_quant == gold_ans and gold_ans != "") else 0
        
        # Dynamic trajectory tracking along quantized model's generated path
        _, _, edl_bits = compute_dynamic_trajectory_edl(
            tokenizer, model_base, model_peft, prompt, gen_text_quant
        )
        
        results.append({
            "static_nll_gap_nats": static_gap,
            "trajectory_edl_bits": edl_bits,
            "success_base": success_base,
            "success_quant": success_quant
        })
        
    df = pd.DataFrame(results)
    metrics = {
        f"eval_{state_label}/base_accuracy": df['success_base'].mean() * 100,
        f"eval_{state_label}/quant_accuracy": df['success_quant'].mean() * 100,
        f"eval_{state_label}/mean_static_gap": df['static_nll_gap_nats'].mean(),
        f"eval_{state_label}/mean_trajectory_edl": df['trajectory_edl_bits'].mean()
    }
    wandb.log(metrics)
    print(f"Results [{state_label.upper()}]: Quant Accuracy = {metrics[f'eval_{state_label}/quant_accuracy']:.2f}%, Mean EDL = {metrics[f'eval_{state_label}/mean_trajectory_edl']:.4f} bits")
    return metrics

def main():
    args = parse_args()
    clean_model_name = args.model_id.split("/")[-1]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    run_title = f"Train_{clean_model_name}_{args.dataset}_E{args.epochs}_LR{args.lr}_{timestamp}"
    
    # 1. Initialize Parameterized WandB
    wandb.init(project=args.project_name, name=run_title, config=vars(args))
    
    # 2. Fetch Separated Train and Test splits
    train_dataset = load_and_prepare_train_dataset(args.dataset, sample_size=args.num_train_samples)
    eval_dataset = load_and_prepare_dataset(args.dataset, sample_size=args.eval_sample_size)
    
    # 3. Load Models via model.py layout
    tokenizer, model_base, model_quant = load_models_and_tokenizer(args.model_id)
    
    # 4. Inject Low-Rank Trainable Adapters into the 4-bit Model (QLoRA)
    print("\nPreparing quantized model structures for adapter injection...")
    model_quant.config.use_cache = False  # Avoid conflicts with gradient checkpointing
    model_quant = prepare_model_for_kbit_training(model_quant)
    
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "v_proj"], # Universally targets attention maps in Qwen/Pythia
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model_peft = get_peft_model(model_quant, lora_config)
    model_peft.print_trainable_parameters()
    
    # 5. Run Initial Pre-training Baseline Evaluation Checkpoint
    run_evaluation_checkpoint(tokenizer, model_base, model_peft, eval_dataset, args, state_label="pre_train")
    
    # 6. Set Up Optimization Engine
    optimizer = AdamW(model_peft.parameters(), lr=args.lr)
    model_peft.train()
    
    print(f"\nLaunching Fine-Tuning Execution Loop ({args.epochs} Epochs)...")
    global_step = 0
    
    for epoch in range(args.epochs):
        print(f"\n--- Starting Epoch {epoch + 1}/{args.epochs} ---")
        
        # Simple manual batch accumulation loop
        for i in range(0, len(train_dataset), args.batch_size):
            batch_samples = train_dataset[i:i + args.batch_size]
            total_loss = 0.0
            optimizer.zero_grad()
            
            for sample in batch_samples:
                full_text = sample["prompt"] + " " + sample["target_text"]
                inputs = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=512).to("cuda")
                
                # Clone inputs to set up autoregressive masking targets
                labels = inputs.input_ids.clone()
                prompt_len = len(tokenizer(sample["prompt"], truncation=True, max_length=512).input_ids)
                labels[:, :prompt_len] = -100  # Only compute gradients on the downstream answer tokens
                
                outputs = model_peft(**inputs, labels=labels)
                loss = outputs.loss / len(batch_samples) # Scale for micro-batch size
                loss.backward()
                total_loss += loss.item()
                
            optimizer.step()
            global_step += 1
            
            # Log continuous sample losses live to your dashboard
            wandb.log({"train/loss": total_loss * len(batch_samples), "train/global_step": global_step})
            
            if global_step % 10 == 0 or i == 0:
                print(f"Step {global_step} | Train Cross-Entropy Loss: {total_loss * len(batch_samples):.4f}")
                
    # 7. Post-Training Post-Mortem Audit Sweep
    model_peft.eval()
    run_evaluation_checkpoint(tokenizer, model_base, model_peft, eval_dataset, args, state_label="post_train")
    
    # 8. Save Final Adapter Weights to Spartan Scratch/Project Storage Space safely
    output_dir = f"saved_adapters_{args.dataset}_{timestamp}"
    model_peft.save_pretrained(output_dir)
    print(f"\nFine-Tuning complete! Trainable adapter checkpoints written safely to: './{output_dir}'")
    wandb.finish()

if __name__ == "__main__":
    main()