# main.py
import argparse
import math
import time
import numpy as np
import torch

from dataset import get_dataset
from models import SimpleMLP, MiniVGG, AuthorVGG
from engine import train_on_block, evaluate_block_loss, count_parameters

def run_prequential_eval(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Active Device Configuration: {device}")
    
    # Ingest data components dynamically
    dataset, channels, flat_dim, num_classes = get_dataset(args.dataset, args.data_dir)
    total_samples = len(dataset)
    
    if args.model_type.lower() == 'mlp':
        # Establish expanding geometric step pacing bounds
        timesteps = [8 * (2**i) for i in range(int(math.log2(total_samples / 8)) + 1)]
    else:
        timesteps = [10 * (2**i) for i in range(int(math.log2(total_samples / 8)))]
    
    if timesteps[-1] < total_samples:
        timesteps.append(total_samples)
        
    print(f"Dataset Size: {total_samples} samples.")
    print(f"Block Interval Step Boundaries: {timesteps}")

    # Evaluate the starting uniform block size baseline
    t1 = timesteps[0]
    total_codelength_bits = t1 * math.log2(num_classes)
    print(f"\n--- Initializing Compression Cycle ---")
    print(f"Block 0 [0:{t1}] processed using uniform prior baseline. Cost: {total_codelength_bits:.2f} bits.")

    all_indices = np.arange(total_samples)
    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        np.random.shuffle(all_indices)


    history_accuracy = []
    
    # Loop over sequential transmission intervals
    for s in range(len(timesteps) - 1):
        t_current = timesteps[s]
        t_next = timesteps[s+1]
        
        # Instantiate clean model components for the new evaluation round
        if args.model_type.lower() == 'mlp':
            model = SimpleMLP(input_dim=flat_dim, num_classes=num_classes).to(device)
        else:
            model = AuthorVGG(in_channels=channels, num_classes=num_classes).to(device)
            
        train_indices = all_indices[:t_current]
        eval_indices = all_indices[t_current:t_next]
        
        # Train model to convergence on all current historical elements
        t0 = time.time()
        train_on_block(model, dataset, train_indices, device, 
                       lr=args.lr, epochs=args.epochs, batch_size=args.batch_size)
        train_time = time.time() - t0
        
        # Evaluate performance logs across upcoming block stream
        block_bits, block_acc = evaluate_block_loss(model, dataset, eval_indices, device, 
                                                    batch_size=args.batch_size)
        
        total_codelength_bits += block_bits
        history_accuracy.append(block_acc)
        
        print(f"Step {s+1}/{len(timesteps)-1} | Segment limits: [{t_current}:{t_next}] (N={len(eval_indices)})")
        print(f"  > Epoch Pass Time ({args.epochs} passes): {train_time:.2f}s")
        print(f"  > Target Prediction Accuracy: {block_acc * 100:.2f}%")
        print(f"  > Step Cost: {block_bits:.2f} bits | Cumulative Length: {total_codelength_bits:.2f} bits")

    # Metrics Summary Outputs
    uniform_total_bits = total_samples * math.log2(num_classes)
    compression_ratio = total_codelength_bits / uniform_total_bits

    total_params, trainable_params = count_parameters(model)
    print(f"Model Architecture Initialized. Structural Capacity: {total_params:,} total parameters.")
    
    print(f"\n==================================================")
    print(f"             FINAL COMPRESSION SUMMARY            ")
    print(f"==================================================")
    print(f"Model Structure Type:      {args.model_type.upper()}")
    print(f"Network Total Parameters:  {total_params:,}")
    print(f"Network Trainable Params:  {trainable_params:,}")
    print(f"Target Data Space:         {args.dataset.upper()}")
    print(f"Empirical Code Score:      {total_codelength_bits / 1000:.3f} kbits")
    print(f"Uniform Baseline Bounds:   {uniform_total_bits / 1000:.3f} kbits")
    print(f"Resulting Compression Ratio: {compression_ratio:.4f}")
    print(f"Mean Tracking Step Accuracy: {np.mean(history_accuracy) * 100:.2f}%")
    print(f"==================================================")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Modular Prequential Generalization Bound Runner")
    parser.add_argument('--dataset', type=str, default='mnist', choices=['mnist', 'cifar10'])
    parser.add_argument('--model_type', type=str, default='vgg', choices=['mlp', 'vgg'])
    parser.add_argument('--epochs', type=int, default=5, help="Optimization passes per block evaluation step.")
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--data_dir', type=str, default='./data')
    
    args = parser.parse_args()
    run_prequential_eval(args)