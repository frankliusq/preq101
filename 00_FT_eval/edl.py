# edl.py
import numpy as np
import torch

def convert_nats_to_bits(nats_value: float) -> float:
    """Converts Negative Log-Likelihood from nats (base-e) to bits (base-2)."""
    return nats_value / np.log(2)

def compute_sequence_nll(tokenizer, model, prompt: str, target_text: str):
    """
    Computes the standard target-masked cross-entropy loss (in nats) 
    for a single sequence instance (Teacher-Forcing).
    """
    full_text = prompt + " " + target_text
    inputs = tokenizer(full_text, return_tensors="pt").to("cuda")
    target_ids = inputs.input_ids.clone()
    prompt_len = len(tokenizer(prompt).input_ids)
    target_ids[:, :prompt_len] = -100 
    
    with torch.no_grad():
        outputs = model(**inputs, labels=target_ids)
        target_token_count = (target_ids != -100).sum().item()
        if target_token_count == 0: 
            return 0.0
        # cross-entropy loss is average nats per token
        total_nll_nats = outputs.loss.item() * target_token_count
    return total_nll_nats

def calculate_edl_integral(online_losses_nats: list, final_test_loss_nats: float) -> float:
    """
    Computes the true Excess Description Length (EDL) in bits.
    EDL = Sum_over_steps (Step_Online_Loss_t - Asymptotic_Baseline_L*)
    """
    online_array = np.array(online_losses_nats)
    # Area calculation over the training trajectory
    excess_nats = np.sum(online_array - final_test_loss_nats)
    
    # EDL must be operationalized in bits (base-2 description length)
    edl_bits = convert_nats_to_bits(excess_nats)
    
    return edl_bits
    # return max(0.0, edl_bits) # Analytically non-negative in expectation

def generate_text_greedy(tokenizer, model, prompt: str, max_new_tokens: int = 512):
    """Generates an unconstrained greedy autoregressive rollout trajectory."""
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    prompt_len = inputs.input_ids.shape[1]
    with torch.no_grad():
        gen_outputs = model.generate(
            **inputs, 
            max_new_tokens=max_new_tokens, 
            do_sample=False, 
            pad_token_id=tokenizer.eos_token_id
        )
    return tokenizer.decode(gen_outputs[0][prompt_len:], skip_special_tokens=True)