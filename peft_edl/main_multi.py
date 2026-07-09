# main_multi_dataset.py
import argparse
import os
import csv
from datetime import datetime
import torch
import wandb
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from data_multi import SequenceProcessEDLDataset, edl_collate_fn
from model import get_module_isolated_model
from edl import IsolatedEDLTracker

def log_to_csv(dataset, track_type, train_sample, lr, epochs, lora_r, lora_alpha, metrics, test_loss_nats):
    csv_file = "multi_dataset_edl_experiments_registry.csv"
    
    headers = [
        "timestamp", "dataset", "track_type", "train_samples", "lr", "epochs", 
        "lora_r", "lora_alpha", "total_mdl_bits", "residual_test_cost_bits", 
        "total_edl_bits", "per_token_edl_bits", "final_test_loss_nats"
    ]
    
    row_data = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": dataset,
        "track_type": track_type,
        "train_samples": train_sample,
        "lr": lr,
        "epochs": epochs,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "total_mdl_bits": metrics["bits/total_mdl"],
        "residual_test_cost_bits": metrics["bits/residual_test_cost"],
        "total_edl_bits": metrics["bits/total_edl"],
        "per_token_edl_bits": metrics["bits/per_token_edl"],
        "final_test_loss_nats": test_loss_nats
    }
    
    file_exists = os.path.isfile(csv_file)
    with open(csv_file, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_data)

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

def run_track(dataset="gsm8k", track_type="global", epochs=5, train_sample=1000, lr=2e-5, lora_r=8, lora_alpha=16):
    print(f"--> Initializing Run: Dataset={dataset} | Track={track_type} | r={lora_r}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B", trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    wandb.init(
        project="module-wise-edl-distribution",
        name=f"{dataset}-{track_type}-r{lora_r}-lr{lr}",
        config={
            "dataset": dataset,
            "track_type": track_type,
            "epochs": epochs,
            "train_sample": train_sample,
            "learning_rate": lr,
            "lora_rank": lora_r,
            "lora_alpha": lora_alpha
        }
    )
    
    # Initialize updated flexible dataset class
    train_set = SequenceProcessEDLDataset(split="train", num_samples=train_sample, dataset_name=dataset, tokenizer=tokenizer)
    test_set = SequenceProcessEDLDataset(split="test", num_samples=100, dataset_name=dataset, tokenizer=tokenizer)
    
    # Use the dynamic collation function to handle variable padded sentence sequence shapes
    collate_fn = lambda b: edl_collate_fn(b, tokenizer.pad_token_id)
    train_loader = DataLoader(train_set, batch_size=4, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_set, batch_size=8, collate_fn=collate_fn)
    
    model = get_module_isolated_model(track_type=track_type, lora_r=lora_r, lora_alpha=lora_alpha).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    tracker = IsolatedEDLTracker()
    
    global_step = 0
    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            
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
            
    test_loss_nats = evaluate_test_loss(model, test_loader, device)
    metrics = tracker.finalize_edl(test_loss_nats)
    
    log_to_csv(dataset, track_type, train_sample, lr, epochs, lora_r, lora_alpha, metrics, test_loss_nats)
    
    wandb.log({
        "final/total_mdl_bits": metrics["bits/total_mdl"],
        "final/residual_test_cost_bits": metrics["bits/residual_test_cost"],
        "final/total_edl_bits": metrics["bits/total_edl"],
        "final/per_token_edl_bits": metrics["bits/per_token_edl"],
        "final/test_loss_nats": test_loss_nats
    })
    
    wandb.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # ADD DYNAMIC DATASET ARGUMENT HERE
    parser.add_argument("--dataset", type=str, default="gsm8k", choices=["gsm8k", "imdb", "mbpp"])
    parser.add_argument("--track", type=str, default="global", choices=["attention", "mlp", "global", "full"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--train_sample", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    args = parser.parse_args()
    
    run_track(
        dataset=args.dataset,
        track_type=args.track,
        epochs=args.epochs,
        train_sample=args.train_sample,
        lr=args.lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha
    )