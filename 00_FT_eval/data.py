import os
from datasets import load_dataset

CACHE_DIR = "./cache"
os.makedirs(CACHE_DIR, exist_ok=True)

def load_and_prepare_dataset(dataset_name: str, split_type: str = "test", sample_size: int = 100):
    """
    Unified loader for train and test splits.
    split_type should be 'train' or 'test'.
    """
    dataset_name = dataset_name.lower().strip()
    prepared_data = []

    if dataset_name == "gsm8k":
        hf_split = f"{split_type}[:{sample_size}]" if split_type == "test" else f"train[:{sample_size}]"
        dataset = load_dataset("openai/gsm8k", "main", split=hf_split, cache_dir=CACHE_DIR)
        for item in dataset:
            try:
                gold_answer = item['answer'].split("#### ")[1].strip()
            except IndexError:
                gold_answer = ""
            prepared_data.append({
                "prompt": f"Question: {item['question']}\nAnswer step-by-step:",
                "target_text": item['answer'],
                "gold_answer": gold_answer
            })

    elif dataset_name == "svamp":
        dataset = load_dataset("ChilleD/svamp", split=f"{split_type}[:{sample_size}]", cache_dir=CACHE_DIR)
        for item in dataset:
            gold_answer = str(int(item['Answer'])) if isinstance(item['Answer'], float) else str(item['Answer']).strip()
            prepared_data.append({
                "prompt": f"Question: {item['Body']} {item['Question']}\nAnswer step-by-step:",
                "target_text": f"The answer is {gold_answer}.",
                "gold_answer": gold_answer
            })

    elif dataset_name == "strategyqa":
        hf_split = f"train[:{sample_size}]" if split_type == "train" else f"train[1000:{1000+sample_size}]"
        dataset = load_dataset("wizall/strategy_qa", split=hf_split, cache_dir=CACHE_DIR)
        for item in dataset:
            gold_answer = "Yes" if item['answer'] is True else "No"
            prepared_data.append({
                "prompt": f"Question: {item['question']}\nAnswer step-by-step with Yes or No:",
                "target_text": f"The final answer is {gold_answer}.",
                "gold_answer": gold_answer
            })
    else:
        raise ValueError(f"Dataset '{dataset_name}' not registered in data.py.")

    return prepared_data