import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

CACHE_DIR = "./cache"
os.makedirs(CACHE_DIR, exist_ok=True)

def load_tokenizer(model_id: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=CACHE_DIR)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer

def load_base_model(model_id: str, load_in_4bit: bool = False):
    if load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4"
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            cache_dir=CACHE_DIR
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            cache_dir=CACHE_DIR
        )
    return model

def attach_peft_adapter(base_model, adapter_path: str):
    """Wraps a loaded model with a pre-trained PEFT adapter."""
    return PeftModel.from_pretrained(base_model, adapter_path)