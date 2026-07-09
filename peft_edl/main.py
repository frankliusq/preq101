import torch
import wandb
import argparse
from torch.utils.data import DataLoader
from data import MathReasoningEDLDataset
from model import get_module_isolated_model
from edl import IsolatedEDLTracker
from transformers import AutoModelForCausalLM

import os
import csv
from datetime import datetime

import os
import csv
from datetime import datetime

def log_to_csv(track_type, train_sample, lr, epochs, metrics, test_loss_nats, lora_r, lora_alpha):
    csv_file = "edl_experiments_registry.csv"
    
    # Flatten out the fields we care about into a single dictionary row
    row_data = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "track_type": track_type,
        "train_samples": train_sample,
        "lr": lr,
        "epochs": epochs,
        "total_mdl_bits": metrics["bits/total_mdl"],
        "residual_test_cost_bits": metrics["bits/residual_test_cost"],
        "total_edl_bits": metrics["bits/total_edl"],
        "per_token_edl_bits": metrics["bits/per_token_edl"],
        "final_test_loss_nats": test_loss_nats,
        "lora rank": lora_r,
        "lora alpha": lora_alpha
    }
    
    file_exists = os.path.isfile(csv_file)
    
    # Open in append mode ('a'). This works cleanly even when multiple
    # lines in a single Slurm script execute consecutively.
    with open(csv_file, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row_data.keys())
        
        if not file_exists:
            writer.writeheader()  # Creates headers on the very first run
            
        writer.writerow(row_data)
    print(f"--> Experiment data successfully appended to {csv_file}")

def evaluate_test_loss(model, dataloader, device):
    model.eval()
    total_loss_nats = 0.0
    total_tokens = 0
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            
            outputs = model(input_ids, labels=labels)
            active_tokens = (labels != -100).sum().item()
            
            if active_tokens > 0:
                total_loss_nats += outputs.loss.item() * active_tokens
                total_tokens += active_tokens
                
    return total_loss_nats / total_tokens if total_tokens > 0 else 0.0

# train_sample = 1000 #originally 400
# lr = 2e-5 #originally 2e-4

def run_track(track_type="global", epochs=5, train_sample=400, lr=2e-5, lora_r=8, lora_alpha=16):
    print(f"!!! RAW PYTHON CHECK: track_type string received is '{track_type}' !!!")
    print(f"Total {train_sample} train samples !!!")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    wandb.init(
        project="module-wise-edl-distribution",
        name=f"track-{track_type}-{train_sample}-samples-{lr}-{epochs}-epochs",
        config={"track_type": track_type, "epochs": epochs, "model": "Qwen-2.5-1.5B", "train_sample": train_sample,
            "learning_rate": lr,"lora_rank": lora_r,
            "lora_alpha": lora_alpha}
    )
    
    # Initialize datasets
    train_set = MathReasoningEDLDataset(split="train", num_samples=train_sample)
    test_set = MathReasoningEDLDataset(split="test", num_samples=100)
    
    train_loader = DataLoader(train_set, batch_size=4, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=8)
    

    if track_type == "full":
        print("--> Loading Raw Base Model for FULL Parameter Fine-Tuning...")
        model = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen2.5-1.5B",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16, 
            cache_dir="./cache"
        ).to(device)
        
        # Enable gradient checkpointing to drastically reduce activation memory footprint
        model.gradient_checkpointing_enable()
        
        # Explicitly verify all weights are unlocked
        for param in model.parameters():
            param.requires_grad = True
    else:
        model = get_module_isolated_model(track_type=track_type, lora_r=lora_r, lora_alpha=lora_alpha).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    tracker = IsolatedEDLTracker()
    
    global_step = 0
    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            
            # Calculate metrics on CURRENT parameters before weight updates
            outputs = model(input_ids, labels=labels)
            loss = outputs.loss
            
            if epoch == 0:
                tracker.accumulate_prequential_step(loss.item(), labels)
                wandb.log({
                    "train/step_loss_nats": loss.item(),
                    "train/cumulative_tokens": tracker.total_target_tokens,
                    "global_step": global_step
                })
                
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            global_step += 1
            
    # Compute Final Statistics
    test_loss_nats = evaluate_test_loss(model, test_loader, device)
    metrics = tracker.finalize_edl(test_loss_nats)
    
    # Log summary configurations to WandB
    wandb.log({
        "final/total_mdl_bits": metrics["bits/total_mdl"],
        "final/residual_test_cost_bits": metrics["bits/residual_test_cost"],
        "final/total_edl_bits": metrics["bits/total_edl"],
        "final/per_token_edl_bits": metrics["bits/per_token_edl"],
        "final/test_loss_nats": test_loss_nats
    })
    
    print(f"\nTrack [{track_type.upper()}] Evaluation Complete.")
    print(f"Total EDL Gained: {metrics['bits/total_edl']:.2f} bits.")

    # Log to CSV profile
    log_to_csv(track_type, train_sample, lr, epochs, metrics, test_loss_nats, lora_r, lora_alpha)
    wandb.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", type=str, default="global", choices=["full", "attention", "mlp", "global"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--train_sample", type=int, default=3000)

    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    args = parser.parse_args()
    

    run_track(track_type=args.track, 
              epochs=args.epochs, 
              train_sample=args.train_sample, 
              lr=args.lr, 
              lora_r=args.lora_r,
              lora_alpha=args.lora_alpha)