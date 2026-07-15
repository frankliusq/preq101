import argparse
import os
import torch
from torch.optim import AdamW
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import wandb

import matplotlib
matplotlib.use('Agg')  # Forces matplotlib to render headlessly on the cluster node
import matplotlib.pyplot as plt
import numpy as np

from model import load_tokenizer, load_base_model
from data import load_and_prepare_dataset
from edl import compute_sequence_nll, calculate_edl_integral

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--dataset", type=str, default="gsm8k")
    parser.add_argument("--method", type=str, choices=["lora", "qlora"], required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--num_train_samples", type=int, default=100)
    return parser.parse_args()

def main():
    args = parse_args()
    wandb.init(project="edl-llm-generalization", name=f"Train_{args.method}_{args.dataset}_lr{args.lr}", config=vars(args))
    
    train_data = load_and_prepare_dataset(args.dataset, split_type="train", sample_size=args.num_train_samples)
    tokenizer = load_tokenizer(args.model_id)
    
    # Toggle 4-bit load based on method
    load_in_4bit = (args.method == "qlora")
    model = load_base_model(args.model_id, load_in_4bit=load_in_4bit)
    
    if load_in_4bit:
        model = prepare_model_for_kbit_training(model)
        
    lora_config = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM", bias="none"
    )
    model = get_peft_model(model, lora_config)
    
    optimizer = AdamW(model.parameters(), lr=args.lr)
    model.train()
    
    online_loss_history_nats = []
    print(f"\nStarting {args.method.upper()} Training...")
    global_step = 0
    for epoch in range(args.epochs):
        for i in range(0, len(train_data), args.batch_size):
            batch = train_data[i:i + args.batch_size]
            step_loss_nats = 0.0
            optimizer.zero_grad()
            
            for sample in batch:
                full_text = sample["prompt"] + " " + sample["target_text"]
                inputs = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=512).to("cuda")
                labels = inputs.input_ids.clone()
                prompt_len = len(tokenizer(sample["prompt"], truncation=True, max_length=512).input_ids)
                labels[:, :prompt_len] = -100 
                
                outputs = model(**inputs, labels=labels)
                loss = outputs.loss / len(batch)
                loss.backward()
                
                # Accumulate raw token loss in nats per sample
                step_loss_nats += outputs.loss.item() / len(batch)
            
            optimizer.step()
            global_step += 1
            
            # Record the online learning trajectory step
            online_loss_history_nats.append(step_loss_nats)
            wandb.log({"train/loss_nats": step_loss_nats, "step": global_step})
            # if global_step % 10 == 0: print(f"Step {global_step} | Loss: {total_loss * len(batch):.4f}")

    # ─── ADD THIS AFTER TRAINING COMPLETES ───
    print("\nTraining complete. Establishing asymptotic baseline loss (L*)...")
    model.eval()
    
    # Load evaluation dataset to act as our population distribution estimate
    # from data import load_and_prepare_dataset
    eval_dataset = load_and_prepare_dataset(args.dataset, split_type="test", sample_size=50)
    
    
    total_eval_nll = 0.0
    
    for sample in eval_dataset:
        total_eval_nll += compute_sequence_nll(tokenizer, model, sample["prompt"], sample["target_text"])
    
    # Average NLL nats represents L*
    final_test_loss_nats = total_eval_nll / len(eval_dataset)
    
    # Calculate the area/integral using the rewritten edl.py logic
    computed_edl_bits = calculate_edl_integral(online_loss_history_nats, final_test_loss_nats)
    
    print(f"[{args.method.upper()}] Final Generalization Loss (L*): {final_test_loss_nats:.4f} nats")
    print(f"[{args.method.upper()}] Computed Excess Description Length (EDL): {computed_edl_bits:.4f} bits")
    
    # Log the structural information capacity directly to WandB
    wandb.run.summary["edl_absorbed_bits"] = computed_edl_bits
    wandb.run.summary["asymptotic_loss_l_star"] = final_test_loss_nats

    # ... (Prior code computing final_test_loss_nats and computed_edl_bits) ...

    print(f"[{args.method.upper()}] Final Generalization Loss (L*): {final_test_loss_nats:.4f} nats")
    print(f"[{args.method.upper()}] Computed Excess Description Length (EDL): {computed_edl_bits:.4f} bits")
    
    wandb.run.summary["edl_absorbed_bits"] = computed_edl_bits
    wandb.run.summary["asymptotic_loss_l_star"] = final_test_loss_nats

    # ─── ADD THIS PLOTTING BLOCK HERE ───
    print(f"\nGenerating information-theoretic area plot for WandB...")
    try:
        # 1. Initialize the canvas
        fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
        steps = np.arange(1, len(online_loss_history_nats) + 1)
        
        # 2. Plot the online training history trajectory
        ax.plot(steps, online_loss_history_nats, 
                label=r"Online Prequential Loss ($L_{\mathrm{train}}$)", 
                color="#1f77b4", lw=2.5, alpha=0.9)
        
        # 3. Draw the horizontal asymptotic baseline (L*)
        ax.axhline(y=final_test_loss_nats, 
                   label=r"Asymptotic Generalization Baseline ($L^*$)", 
                   color="#d62728", linestyle="--", lw=2.0)
        
        # 4. Geometrically fill the area trapped between them (The True EDL)
        # We convert our lists to numpy arrays to enable positional masking
        history_arr = np.array(online_loss_history_nats)
        ax.fill_between(steps, history_arr, final_test_loss_nats,
                        where=(history_arr > final_test_loss_nats),
                        color="#9467bd", alpha=0.3, 
                        label=f"Excess Description Length\n(EDL: {computed_edl_bits:.2f} bits)")
        
        # 5. Format labels and styling to professional standards
        ax.set_title(f"Information Structural Analysis: Qwen ({args.method.upper()})", fontsize=14, pad=15)
        ax.set_xlabel("Optimization Steps (Compute Axis)", fontsize=11, labelpad=10)
        ax.set_ylabel("Loss Magnitude (Nats per Token)", fontsize=11, labelpad=10)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none")
        
        # Adjust boundaries cleanly
        plt.tight_layout()
        
        # 6. Pipe the active matplotlib figure workspace directly into WandB Dashboard as an image artifact
        wandb.log({"visualizations/edl_area_integral": wandb.Image(fig)})
        
        # Close the local canvas memory pointers completely
        plt.close(fig)
        print("Visualization successfully uploaded to dashboard interface panel.")
        
    except Exception as e:
        print(f"Warning: Plot rendering encountered an anomaly: {e}")
    # ─────────────────────────────────────

    wandb.finish()

    output_dir = f"./adapters_{args.method}"
    model.save_pretrained(output_dir)
    print(f"\nSaved {args.method} adapter to {output_dir}")
    wandb.finish()

if __name__ == "__main__":
    main()