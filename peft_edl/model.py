import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

def get_module_isolated_model(track_type="global", model_name="Qwen/Qwen2.5-1.5B", lora_r=8, lora_alpha=16):
    """
    Initializes a frozen base model paired with an isolated LoRA configuration 
    targeting specific matrix sub-systems.
    """
    base_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, cache_dir="./cache")
    
    # Map tracks to target module matrices
    if track_type == "attention":
        target_modules = ["q_proj", "v_proj"]
    elif track_type == "mlp":
        target_modules = ["gate_proj", "up_proj", "down_proj"]
    elif track_type == "global":
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    else:
        raise ValueError(f"Unknown track type: {track_type}")
        
    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    model = get_peft_model(base_model, peft_config)
    return model

def load_models_and_tokenizer(model_id: str):
    """
    Loads the unified tokenizer, unquantized base model, and the 
    4-bit quantized target model onto the GPU workspace.
    """
    print(f"Initializing Tokenizer: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir="./cache")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading Base Model (High Precision FP16)...")
    model_base = AutoModelForCausalLM.from_pretrained(
        model_id, 
        torch_dtype=torch.float16, 
        device_map="auto", 
        cache_dir="./cache"
    )

    print("Loading Quantized Target Model (4-bit NormalFloat)...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, 
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4"
    )
    model_quant = AutoModelForCausalLM.from_pretrained(
        model_id, 
        quantization_config=bnb_config, 
        device_map="auto", 
        cache_dir="./cache"
    )
    
    return tokenizer, model_base, model_quant