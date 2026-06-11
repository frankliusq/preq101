# dataset.py
from torchvision import datasets, transforms

def get_dataset(name, data_dir="./data"):
    """Dynamically initializes and sets up dataset dimensions/transforms."""
    if name.lower() == 'mnist':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        dataset = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
        return dataset, 1, 28*28, 10
        
    elif name.lower() == 'cifar10':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        dataset = datasets.CIFAR10(data_dir, train=True, download=True, transform=transform)
        return dataset, 3, 32*32*3, 10
    else:
        raise ValueError(f"Dataset '{name}' is not currently configured.")