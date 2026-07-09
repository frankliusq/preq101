# data_multi_dataset.py
import torch
from torch.utils.data import Dataset
from datasets import load_dataset

class SequenceProcessEDLDataset(Dataset):
    def __init__(self, split="train", num_samples=1000, dataset_name="gsm8k", tokenizer=None):
        self.tokenizer = tokenizer
        self.dataset_name = dataset_name.lower()
        self.samples = []

        # Load raw configurations dynamically based on dataset name
        if self.dataset_name == "gsm8k":
            raw_data = load_dataset("gsm8k", "main", split=split, cache_dir="./cache")
        elif self.dataset_name == "imdb":
            raw_data = load_dataset("stanfordnlp/imdb", split=split, cache_dir="./cache")
        elif self.dataset_name == "mbpp":
            # MBPP uses a custom subset distribution, mapping to standard splits
            mbpp_split = "train" if split == "train" else "test"
            raw_data = load_dataset("mbpp", "sanitized", split=mbpp_split, cache_dir="./cache")
        else:
            raise ValueError(f"Unsupported dataset target: {dataset_name}")

        # Enforce your custom slice thresholds
        num_samples = min(num_samples, len(raw_data))
        
        # Pre-process strings into standard Prompt-Response pairs
        for i in range(num_samples):
            item = raw_data[i]
            if self.dataset_name == "gsm8k":
                prompt = f"Question: {item['question']}\nAnswer: "
                response = item['answer']
            elif self.dataset_name == "imdb":
                label_str = "positive" if item['label'] == 1 else "negative"
                prompt = f"Review: {item['text']}\nSentiment: "
                response = label_str
            elif self.dataset_name == "mbpp":
                prompt = f"Task: {item['text']}\nCode:\n"
                response = item['code']
                
            self.samples.append({"prompt": prompt, "response": response})

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        prompt = sample["prompt"]
        response = sample["response"]

        # Tokenize sequences independently to isolate the prompt boundary
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        response_ids = self.tokenizer(response, add_special_tokens=False)["input_ids"]
        
        # Append the terminal end-of-sequence token to response
        response_ids.append(self.tokenizer.eos_token_id)

        input_ids = prompt_ids + response_ids
        
        # Construct the Causal Masking array (-100 tells PyTorch to skip cross-entropy)
        labels = [-100] * len(prompt_ids) + response_ids

        # Truncate long contexts safely to fit GPU limits (e.g., 512 tokens max for speed)
        input_ids = input_ids[:512]
        labels = labels[:512]

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long)
        }

# Collation helper to pad sequences dynamically to the longest batch item
def edl_collate_fn(batch, pad_token_id):
    input_ids = [item["input_ids"] for item in batch]
    labels = [item["labels"] for item in batch]

    padded_inputs = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=pad_token_id)
    padded_labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)

    return {"input_ids": padded_inputs, "labels": padded_labels}