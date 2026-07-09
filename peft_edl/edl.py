import math
import torch
import numpy as np

class IsolatedEDLTracker:
    def __init__(self):
        self.mdl_nats = 0.0
        self.total_target_tokens = 0

    def accumulate_prequential_step(self, mean_batch_loss, labels):
        """
        Converts mean loss back to total absolute nats for target tokens.
        PyTorch averages cross-entropy loss only across non-masked (-100) targets.
        """
        active_tokens = (labels != -100).sum().item()
        if active_tokens > 0:
            self.mdl_nats += mean_batch_loss * active_tokens
            self.total_target_tokens += active_tokens

    def finalize_edl(self, test_loss_per_token_nats):
        """Calculates EDL = MDL - n * L_test."""
        test_cost_total_nats = self.total_target_tokens * test_loss_per_token_nats
        
        edl_nats = self.mdl_nats - test_cost_total_nats
        
        # Output clean metrics in base-2 bits
        return {
            "bits/total_mdl": self.mdl_nats / math.log(2),
            "bits/residual_test_cost": test_cost_total_nats / math.log(2),
            "bits/total_edl": edl_nats / math.log(2),
            "bits/per_token_edl": (edl_nats / self.total_target_tokens) / math.log(2) if self.total_target_tokens > 0 else 0
        }

def compute_sequence_nll_and_gap(tokenizer, model_base, model_quant, prompt: str, target_text: str):
    """
    Computes static token-wise total NLL for BOTH base and quantized models under teacher forcing.
    Returns: (nll_base_nats, nll_quant_nats, static_gap_nats)
    """
    full_text = prompt + " " + target_text
    inputs = tokenizer(full_text, return_tensors="pt").to("cuda")
    target_ids = inputs.input_ids.clone()
    
    prompt_len = len(tokenizer(prompt).input_ids)
    target_ids[:, :prompt_len] = -100 
    
    with torch.no_grad():
        outputs_h = model_base(**inputs, labels=target_ids)
        outputs_q = model_quant(**inputs, labels=target_ids)
        
        target_token_count = (target_ids != -100).sum().item()
        if target_token_count == 0:
            return 0.0, 0.0, 0.0
            
        nll_base = outputs_h.loss.item() * target_token_count
        nll_quant = outputs_q.loss.item() * target_token_count
        
    return nll_base, nll_quant, (nll_quant - nll_base)

def generate_text_greedy(tokenizer, model, prompt: str, max_new_tokens: int = 64) -> str:
    """
    Symmetric baseline text generation function using greedy decoding.
    """
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    prompt_len = inputs.input_ids.shape[1]
    
    with torch.no_grad():
        gen_outputs = model.generate(
            **inputs, 
            max_new_tokens=max_new_tokens, 
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
    generated_tokens = gen_outputs[:, prompt_len:]
    return tokenizer.decode(generated_tokens[0], skip_special_tokens=True)

def compute_dynamic_trajectory_edl(tokenizer, model_base, model_quant, prompt: str, trajectory_text: str):
    """
    Evaluates description lengths on BOTH models along a given trajectory string.
    Returns: (dl_base_bits, dl_quant_bits, edl_bits)
    """
    if not trajectory_text.strip():
        return 0.0, 0.0, 0.0
        
    full_text = prompt + " " + trajectory_text
    inputs = tokenizer(full_text, return_tensors="pt").to("cuda")
    prompt_len = len(tokenizer(prompt).input_ids)
    generated_tokens = inputs.input_ids[:, prompt_len:]
    
    if generated_tokens.shape[1] == 0:
        return 0.0, 0.0, 0.0

    with torch.no_grad():
        logits_h = model_base(inputs.input_ids).logits[:, prompt_len-1:-1, :]
        logits_q = model_quant(inputs.input_ids).logits[:, prompt_len-1:-1, :]
        
    prob_h = torch.log_softmax(logits_h, dim=-1)
    prob_q = torch.log_softmax(logits_q, dim=-1)
    
    gen_toks_extracted = generated_tokens.unsqueeze(-1)
    log_p_h = torch.gather(prob_h, -1, gen_toks_extracted).squeeze(-1)
    log_p_q = torch.gather(prob_q, -1, gen_toks_extracted).squeeze(-1)
    
    dl_h = -log_p_h.sum().item() / np.log(2)
    dl_q = -log_p_q.sum().item() / np.log(2)
    
    return dl_h, dl_q, (dl_q - dl_h)