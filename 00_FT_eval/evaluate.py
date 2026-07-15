import argparse
import re
import gc
from datetime import datetime
import pandas as pd
import torch
import wandb
import os

from model import load_tokenizer, load_base_model, attach_peft_adapter
from data import load_and_prepare_dataset
from edl import compute_sequence_nll, generate_text_greedy
# def extract_numerical_answer(text: str) -> str:
#     # 1. Truncate the string if the model starts hallucinating new questions
#     if "[Question]" in text:
#         text = text.split("[Question]")[0]
#     if "Question:" in text:
#         text = text.split("Question:")[0]
        
#     # 2. Extract digits only from the primary solution block
#     numbers = re.findall(r'\d+', text)
#     return numbers[-1] if numbers else ""

def extract_answer(text: str, dataset_name: str) -> str:
    """
    Unified answer parser that adjusts its string-matching behavior
    based on the specific dataset's expected evaluation format.
    """
    dataset_name = dataset_name.lower().strip()
    
    # Clean up unconstrained model continuation/hallucinations first
    if "[Question]" in text:
        text = text.split("[Question]")[0]
    if "Question:" in text:
        text = text.split("Question:")[0]
        
    text_lower = text.lower().strip()

    # -------------------------------------------------------------
    # Case A & B: Math Datasets (GSM8K and SVAMP)
    # -------------------------------------------------------------
    if dataset_name in ["gsm8k", "svamp"]:
        # This regex captures whole integers, decimals, and negative signs safely
        numbers = re.findall(r'-?\d+\.?\d*', text)
        if numbers:
            # Grab the last number mentioned before the model started repeating templates
            ans = numbers[-1]
            # Strip a trailing decimal point if it accidentally caught punctuation (e.g., "2.")
            if ans.endswith('.'): 
                ans = ans[:-1]
            return ans
        return ""

    # -------------------------------------------------------------
    # Case C: Logic Dataset (StrategyQA)
    # -------------------------------------------------------------
    elif dataset_name == "strategyqa":
        # Look specifically for standalone 'yes' or 'no' occurrences near the end or in a conclusion phrase
        # A simple fallback pattern matching priority:
        if "the answer is yes" in text_lower or "the final answer is yes" in text_lower:
            return "Yes"
        elif "the answer is no" in text_lower or "the final answer is no" in text_lower:
            return "No"
        
        # Slower fallback: check if standard keywords are present anywhere in the remaining block
        has_yes = "yes" in text_lower
        has_no = "no" in text_lower
        
        if has_yes and not has_no: return "Yes"
        if has_no and not has_yes: return "No"
        
        # If the model output is ambiguous or generated both words in conflict
        return ""

    else:
        raise ValueError(f"Dataset extractor protocol for '{dataset_name}' not identified.")

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--dataset", type=str, default="gsm8k")
    parser.add_argument("--eval_samples", type=int, default=50)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    return parser.parse_args()

def evaluate_model_state(state_name, tokenizer, control_base, eval_model, dataset, args):
    """Evaluates a specific model state and returns results dicts."""
    print(f"\n--- Evaluating State: {state_name} ---")
    results = []
    
    for idx, item in enumerate(dataset):
        prompt = item["prompt"]
        gold_ans = item["gold_answer"]
        
        # NLL Evaluation
        # nll_control = compute_sequence_nll(tokenizer, control_base, prompt, item["target_text"])
        # nll_eval = compute_sequence_nll(tokenizer, eval_model, prompt, item["target_text"])
        
        # Generation & Accuracy
        gen_text = generate_text_greedy(tokenizer, eval_model, prompt, max_new_tokens=args.max_new_tokens)
        ans_pred = extract_answer(gen_text, args.dataset)
        is_correct = 1 if (ans_pred == gold_ans and gold_ans != "") else 0
        
        # # SS EDL Evaluation
        # _, _, edl_bits = compute_dynamic_edl(tokenizer, control_base, eval_model, prompt, gen_text)
        
        results.append({
            "sample_index": idx,
            "state": state_name,
            # "nll_nats": nll_eval,
            # "static_gap_nats": nll_eval - nll_control,
            "accuracy": is_correct
        })
        
        # 1. LIVE TEXT RESPONSE LOGGING & PER-SAMPLE METRICS
        wandb.log({
            "global_step": idx,
            # f"{state_name}/sample_nll": nll_eval,
            f"{state_name}/sample_accuracy": is_correct,
            f"{state_name}/text_responses": wandb.Html(
                f"<b>Prompt:</b> {prompt}<br>"
                f"<b>Gold Answer:</b> {gold_ans} | <b>Predicted Answer:</b> {ans_pred}<br>"
                f"<span style='color:blue'><b>Generated Output Trajectory:</b></span> {gen_text}<hr>"
            )
        })

        
    return results

def main():
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    clean_model_name = args.model_id.split("/")[-1]
    csv_filename = f"eval_{clean_model_name}_{args.dataset}_{timestamp}.csv"
    
    wandb.init(project="edl-llm-generalization", name=f"Eval_5States_{timestamp}", config=vars(args))
    dataset = load_and_prepare_dataset(args.dataset, split_type="test", sample_size=args.eval_samples)
    tokenizer = load_tokenizer(args.model_id)
    
    all_results = []
    
    # -------------------------------------------------------------
    # STAGE 1: FP16 Evaluations (State 0 and State 3)
    # -------------------------------------------------------------
    print("\n[Loading High-Precision Base Model]")
    base_fp16 = load_base_model(args.model_id, load_in_4bit=False)
    
    # State 0: Raw FP16 Model (Control)
    all_results.extend(evaluate_model_state("State_0_Raw", tokenizer, base_fp16, base_fp16, dataset, args))
    
    # State 3: Standard LoRA
    if os.path.exists("./adapters_lora"):
        lora_model = attach_peft_adapter(base_fp16, "./adapters_lora")
        all_results.extend(evaluate_model_state("State_3_LoRA", tokenizer, base_fp16, lora_model, dataset, args))
        # Unload adapter to free memory
        lora_model.unload()
    else:
        print("Skipping State 3: ./adapters_lora not found.")
        
    # Clear Memory heavily before loading 4-bit versions
    del base_fp16
    gc.collect()
    torch.cuda.empty_cache()
    
    # -------------------------------------------------------------
    # STAGE 2: 4-Bit Evaluations (State 1, State 4, State 2)
    # -------------------------------------------------------------
    print("\n[Loading 4-Bit Base Model and FP16 Control for EDL Tracking]")
    base_4bit = load_base_model(args.model_id, load_in_4bit=True)
    control_fp16 = load_base_model(args.model_id, load_in_4bit=False) # Needed only to calculate EDL delta against base
    
    # State 1: PTQ Base
    all_results.extend(evaluate_model_state("State_1_PTQ", tokenizer, control_fp16, base_4bit, dataset, args))
    
    # State 4: LoRA + PTQ (Attach high-precision LoRA to 4-bit model)
    if os.path.exists("./adapters_lora"):
        lora_ptq_model = attach_peft_adapter(base_4bit, "./adapters_lora")
        all_results.extend(evaluate_model_state("State_4_LoRA_PTQ", tokenizer, control_fp16, lora_ptq_model, dataset, args))
        lora_ptq_model.unload()
        
    # State 2: QLoRA
    if os.path.exists("./adapters_qlora"):
        qlora_model = attach_peft_adapter(base_4bit, "./adapters_qlora")
        all_results.extend(evaluate_model_state("State_2_QLoRA", tokenizer, control_fp16, qlora_model, dataset, args))
        qlora_model.unload()
    else:
        print("Skipping State 2: ./adapters_qlora not found.")
        
    # # Export File v0
    # df = pd.DataFrame(all_results)
    # df.to_csv(csv_filename, index=False)
    # wandb.finish()
    # print(f"\nEvaluation Matrix complete! Data safely saved to {csv_filename}")
    # if os.path.exists("./adapters_qlora"):
    #     qlora_model = attach_peft_adapter(base_4bit, "./adapters_qlora")
    #     all_results.extend(evaluate_model_state("State_2_QLoRA", tokenizer, control_fp16, qlora_model, dataset, args))
    #     qlora_model.unload()
    # else:
    #     print("Skipping State 2: ./adapters_qlora not found.")
        
    # 2. STATE AGGREGATION SUMMARIES LOGGING Export File v1
    df = pd.DataFrame(all_results)
    df.to_csv(csv_filename, index=False)
    
    print("\n=== FINAL STATE PERFORMANCE DATABASE SUMMARY ===")
    # Loop over unique recorded conditions to map out baseline summary cards
    for state in df["state"].unique():
        for state in df["state"].unique():
            state_slice = df[df["state"] == state]
            # total_nll = state_slice["nll_nats"].sum()
            total_correct = state_slice["accuracy"].sum()
            avg_accuracy = state_slice["accuracy"].mean() * 100
            
            # Assign training-time EDL constants manually to their respective states
            # Since Raw and PTQ cannot have EDL, they remain 0.0
            if state == "State_2_QLoRA":
                state_edl = "Read from QLoRA WandB Summary"
            elif state in ["State_3_LoRA", "State_4_LoRA_PTQ"]:
                state_edl = "Read from Standard LoRA WandB Summary"
            else:
                state_edl = "0.0 (Undefined - No Tuning Process Conducted)"
                
            # print(f"[{state}] Total NLL: {total_nll:.2f} nats | Correct: {total_correct}/{len(state_slice)} ({avg_accuracy:.1f}%) | True EDL: {state_edl}")

        # Log aggregated metric configurations into explicit dashboard cards
        # wandb.run.summary[f"summary_{state}/total_nll_nats"] = total_nll
        wandb.run.summary[f"summary_{state}/count_correct"] = int(total_correct)
        wandb.run.summary[f"summary_{state}/final_accuracy_pct"] = avg_accuracy
        # wandb.run.summary[f"summary_{state}/mean_trajectory_edl_bits"] = mean_edl

    wandb.log({"summary/master_metrics_table": wandb.Table(dataframe=df)})
    wandb.finish()

if __name__ == "__main__":
    main()