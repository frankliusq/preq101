import torch
from torch.utils.data import Dataset
from datasets import load_dataset
from transformers import AutoTokenizer


class MathReasoningEDLDataset(Dataset):
    def __init__(self, split="train", num_samples=500, max_length=256, model_name="Qwen/Qwen2.5-1.5B"):
        """
        Prepares math word problems. Uses label masking (-100) on the prompt
        and true padding tokens using the attention mask, ensuring the EOS token 
        remains unmasked for accurate EDL calculation.
        """

        # 1. Initialize Tokenizer with remote code support
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, 
            trust_remote_code=True, 
            use_fast=True, 
            cache_dir="./cache"
        )
        
        # 2. Handle Padding safely
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load dataset with cache directory specified
        self.dataset = load_dataset("gsm8k", "main", split=split, cache_dir="./cache")
        
        self.input_ids_list = []
        self.labels_list = []
        
        count = 0
        for item in self.dataset:
            if count >= num_samples:
                break
                
            prompt = f"Question: {item['question']}\nAnswer: "
            full_text = f"{prompt}{item['answer']}{self.tokenizer.eos_token}"
            
            # Tokenize both the prompt and the full sequence with attention masks
            prompt_enc = self.tokenizer(prompt, add_special_tokens=False)
            full_enc = self.tokenizer(
                full_text, 
                max_length=max_length, 
                truncation=True, 
                padding="max_length",
                return_tensors="pt"
            )
            
            # Remove the batch dimension added by return_tensors="pt"
            input_ids = full_enc["input_ids"].squeeze(0)
            attention_mask = full_enc["attention_mask"].squeeze(0)
            
            labels = input_ids.clone()
            
            # 3. Mask out prompt tokens so the model is not graded on the question format
            prompt_len = len(prompt_enc["input_ids"])
            labels[:prompt_len] = -100
            
            # 4. FIX: Mask out ONLY true structural padding positions using the attention mask.
            # Wherever attention_mask == 0, it's a padding token. This guarantees that the 
            # text's actual EOS token (where attention_mask == 1) remains perfectly intact.
            labels[attention_mask == 0] = -100
            
            self.input_ids_list.append(input_ids)
            self.labels_list.append(labels)
            count += 1
            
        self.input_ids = torch.stack(self.input_ids_list)
        self.labels = torch.stack(self.labels_list)

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return {"input_ids": self.input_ids[idx], "labels": self.labels[idx]}

def load_and_prepare_dataset(dataset_name: str, sample_size: int = 100):
    """
    Central router that downloads specific benchmarks and homogenizes them
    into uniform dictionary structures for main.py execution loops.
    """
    dataset_name = dataset_name.lower().strip()
    prepared_data = []

    # -------------------------------------------------------------
    # ROUTE A: GSM8K PROCESSING
    # -------------------------------------------------------------
    if dataset_name == "gsm8k":
        print(f"Loading benchmark split: GSM8K via openai/gsm8k (Size: {sample_size})")
        
        # FIX: Changed "gsm8k" to "openai/gsm8k" to satisfy the URI parser
        dataset = load_dataset("openai/gsm8k", "main", split=f"test[:{sample_size}]")
        
        for item in dataset:
            prompt = f"Question: {item['question']}\nAnswer step-by-step:"
            try:
                gold_answer = item['answer'].split("#### ")[1].strip()
            except IndexError:
                gold_answer = ""
            prepared_data.append({
                "prompt": prompt,
                "target_text": item['answer'],
                "gold_answer": gold_answer
            })

    # -------------------------------------------------------------
    # ROUTE B: SVAMP PROCESSING 
    # -------------------------------------------------------------
    elif dataset_name == "svamp":
        print(f"Loading benchmark split: SVAMP (Size: {sample_size})")
        dataset = load_dataset("ChalkID/svamp", split=f"test[:{sample_size}]")
        for item in dataset:
            prompt = f"Question: {item['Body']} {item['Question']}\nAnswer step-by-step:"
            gold_answer = str(int(item['Answer'])) if isinstance(item['Answer'], float) else str(item['Answer']).strip()
            prepared_data.append({
                "prompt": prompt,
                "target_text": f"The answer is {gold_answer}.",
                "gold_answer": gold_answer
            })

    # -------------------------------------------------------------
    # ROUTE C: STRATEGYQA PROCESSING 
    # -------------------------------------------------------------
    elif dataset_name == "strategyqa":
        print(f"Loading benchmark split: StrategyQA (Size: {sample_size})")
        dataset = load_dataset("wizao/strategy_qa", split=f"train[:{sample_size}]")
        for item in dataset:
            prompt = f"Question: {item['question']}\nAnswer step-by-step with Yes or No:"
            gold_answer = "Yes" if item['answer'] is True else "No"
            prepared_data.append({
                "prompt": prompt,
                "target_text": f"The final answer is {gold_answer}.",
                "gold_answer": gold_answer
            })
            
    else:
        raise ValueError(f"Dataset identity string '{dataset_name}' not identified in data.py module registry.")

    return prepared_data


def load_and_prepare_train_dataset(dataset_name: str, sample_size: int = 100):
    """
    Fetches the standard training splits for downstream fine-tuning.
    """
    dataset_name = dataset_name.lower().strip()
    prepared_data = []

    if dataset_name == "gsm8k":
        print(f"Loading training split: openai/gsm8k (Size: {sample_size})")
        dataset = load_dataset("openai/gsm8k", "main", split=f"train[:{sample_size}]")
        for item in dataset:
            prepared_data.append({
                "prompt": f"Question: {item['question']}\nAnswer step-by-step:",
                "target_text": item['answer']
            })
    elif dataset_name == "svamp":
        print(f"Loading training split: SVAMP (Size: {sample_size})")
        dataset = load_dataset("ChalkID/svamp", split=f"train[:{sample_size}]")
        for item in dataset:
            prepared_data.append({
                "prompt": f"Question: {item['Body']} {item['Question']}\nAnswer step-by-step:",
                "target_text": f"The answer is {item['Answer']}."
            })
    elif dataset_name == "strategyqa":
        print(f"Loading training split: StrategyQA (Size: {sample_size})")
        # StrategyQA natively uses train split for common files; grab a disjoint slice
        dataset = load_dataset("wizao/strategy_qa", split=f"train[1000:{1000+sample_size}]")
        for item in dataset:
            gold_answer = "Yes" if item['answer'] is True else "No"
            prepared_data.append({
                "prompt": f"Question: {item['question']}\nAnswer step-by-step with Yes or No:",
                "target_text": f"The final answer is {gold_answer}."
            })
    return prepared_data