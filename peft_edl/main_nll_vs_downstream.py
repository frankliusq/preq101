import argparse
import re
from datetime import datetime
import pandas as pd
import wandb

from model import load_models_and_tokenizer
from data import load_and_prepare_dataset
from edl import compute_sequence_nll_and_gap, generate_text_greedy, compute_dynamic_trajectory_edl

def extract_numerical_answer(text: str) -> str:
    """
    Scans generated text strings and captures the final numerical sequence
    to isolate mathematical solutions.
    """
    numbers = re.findall(r'\d+', text)
    return numbers[-1] if numbers else ""

def parse_args():
    """
    Centralized command-line argument parser configuration block.
    Allows for dynamic hyperparameter adjustments without editing code.
    """
    parser = argparse.ArgumentParser(description="Dual-Model Information Theoretic Performance Auditor")
    parser.add_argument(
        "--model_id", 
        type=str, 
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="Hugging Face repo identifier path for target evaluation models."
    )
    parser.add_argument(
        "--dataset", 
        type=str, 
        default="gsm8k",
        choices=["gsm8k", "svamp", "strategyqa"],
        help="Target benchmark dataset name registry switch."
    )
    parser.add_argument(
        "--sample_size", 
        type=int, 
        default=50,
        help="Total problem instances to pull from downstream benchmark records."
    )
    parser.add_argument(
        "--max_new_tokens", 
        type=int, 
        default=512,
        help="Generation horizon limit given to greedy prediction trajectories."
    )
    parser.add_argument(
        "--project_name", 
        type=str, 
        default="edl-llm-generalization",
        help="Target Weights & Biases project folder locator."
    )
    return parser.parse_args()

def main():
    # 1. Parse command-line inputs
    args = parse_args()
    
    # 2. Structure identity strings for pipeline persistence
    # We clean backslashes out of the model name handle to avoid dirty directory paths
    clean_model_name = args.model_id.split("/")[-1]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Generate the custom run title requested for WandB
    run_title = f"{clean_model_name}_S{args.sample_size}_T{args.max_new_tokens}_{timestamp}"
    csv_filename = f"dual_baseline_{clean_model_name}_{timestamp}.csv"
    
    # 3. Initialize tracked Weights & Biases context dashboard
    wandb.init(
        project=args.project_name,
        name=run_title,
        config=vars(args) # Logs all CLI arguments as hyperparameter inputs automatically
    )
    
    # 4. Pipeline Component Initialization
    tokenizer, model_base, model_quant = load_models_and_tokenizer(args.model_id)
    dataset = load_and_prepare_dataset(dataset_name=args.dataset, sample_size=args.sample_size)
    
    results = []
    
    print(f"\nStarting Dual-Model Audit: {run_title}")
    print(f"Results database will write to: {csv_filename}\n")
    
    # 5. Execution & Measurement Loop
    for idx, item in enumerate(dataset):
        prompt = item["prompt"]
        target_text = item["target_text"]
        gold_ans = item["gold_answer"]
        
        # Static Cross-Entropy Assessments (Teacher Forcing)
        nll_b, nll_q, static_gap = compute_sequence_nll_and_gap(
            tokenizer, model_base, model_quant, prompt, target_text
        )
        
        # Dynamic Generative Rollouts
        gen_text_base = generate_text_greedy(tokenizer, model_base, prompt, max_new_tokens=args.max_new_tokens)
        gen_text_quant = generate_text_greedy(tokenizer, model_quant, prompt, max_new_tokens=args.max_new_tokens)
        
        # Accuracy Check Calculations
        ans_base = extract_numerical_answer(gen_text_base)
        ans_quant = extract_numerical_answer(gen_text_quant)
        
        success_base = 1 if (ans_base == gold_ans and gold_ans != "") else 0
        success_quant = 1 if (ans_quant == gold_ans and gold_ans != "") else 0
        
        # Dynamic Description Length Analysis along Compressed Trajectories
        dl_b_traj, dl_q_traj, edl_bits = compute_dynamic_trajectory_edl(
            tokenizer, model_base, model_quant, prompt, gen_text_quant
        )
        
        results.append({
            "sample_index": idx,
            "base_nll_nats": nll_b,
            "quant_nll_nats": nll_q,
            "static_nll_gap_nats": static_gap,
            "trajectory_edl_bits": edl_bits,
            "success_base": success_base,
            "success_quant": success_quant
        })
        
        # Live Stream Metrics directly to Dashboard
        wandb.log({
            "step": idx,
            "metrics/base_nll_nats": nll_b,
            "metrics/quant_nll_nats": nll_q,
            "metrics/static_nll_gap_nats": static_gap,
            "metrics/trajectory_edl_bits": edl_bits,
            "accuracy/base_current": success_base,
            "accuracy/quant_current": success_quant,
            "debug/completions": wandb.Html(
                f"<b>Prompt:</b> {prompt}<br>"
                f"<b>Gold Answer:</b> {gold_ans}<br>"
                f"<span style='color:green'><b>Base Gen (Ans: {ans_base}):</b></span> {gen_text_base}<br>"
                f"<span style='color:orange'><b>Quant Gen (Ans: {ans_quant}):</b></span> {gen_text_quant}"
            )
        })
        
        if (idx + 1) % 10 == 0:
            print(f"Logged progress updates for {idx + 1}/{args.sample_size} records.")
            
    # 6. Compile Results Matrix & Export File Checkpoint
    df = pd.DataFrame(results)
    df.to_csv(csv_filename, index=False)
    
    # Update Run Summary metadata blocks
    wandb.run.summary["final/base_accuracy"] = df['success_base'].mean() * 100
    wandb.run.summary["final/quant_accuracy"] = df['success_quant'].mean() * 100
    wandb.run.summary["final/mean_static_gap"] = df['static_nll_gap_nats'].mean()
    wandb.run.summary["final/mean_trajectory_edl"] = df['trajectory_edl_bits'].mean()
    
    wandb.log({"summary/dual_metrics_table": wandb.Table(dataframe=df)})
    wandb.finish()
    
    print(f"\nAudit complete! Execution output history stored at: '{csv_filename}'")

if __name__ == "__main__":
    main()