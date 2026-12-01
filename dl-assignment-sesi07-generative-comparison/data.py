import torch
from torch.utils.data import DataLoader, Subset, TensorDataset, random_split
from torchvision import datasets
import config as C

def _load_full():
    tr = datasets.FashionMNIST(str(C.DATA_DIR), train=True, download=True)
    te = datasets.FashionMNIST(str(C.DATA_DIR), train=False, download=True)
    x = torch.cat([tr.data, te.data]).float().div(255.0).unsqueeze(1)   # (70000,1,28,28) di [0,1]
    y = torch.cat([tr.targets, te.targets]).long()
    return x, y

def get_splits():
    x, y = _load_full()
    full = TensorDataset(x, y)
    n = len(full)
    n_train, n_val = int(0.8 * n), int(0.1 * n)
    n_test = n - n_train - n_val
    g = torch.Generator().manual_seed(C.SEED)
    train, val, test = random_split(full, [n_train, n_val, n_test], generator=g)
    if C.QUICK:
        a, b, c = C.QUICK_SIZES
        train, val, test = Subset(train, range(a)), Subset(val, range(b)), Subset(test, range(c))
    return train, val, test

def split_tensors(ds):
    if isinstance(ds, TensorDataset):
        return ds.tensors
    x, y = split_tensors(ds.dataset)
    idx = torch.as_tensor(list(ds.indices))
    return x[idx], y[idx]

def get_loaders():
    train, val, test = get_splits()
    g = torch.Generator().manual_seed(C.SEED)
    train_loader = DataLoader(train, batch_size=C.BATCH_SIZE, shuffle=True, generator=g)
    val_loader = DataLoader(val, batch_size=C.BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test, batch_size=C.BATCH_SIZE, shuffle=False)
    return train_loader, val_loader, test_loader