
import torch
from torch.utils.data import Dataset, DataLoader, random_split


class MLP(torch.nn.Module):
    def __init__(self, in_features: int, hidden: int,
                 out_features: int, drop=0.2):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_features=in_features, out_features=hidden),
            torch.nn.ReLU(),
            torch.nn.Dropout(drop),
            torch.nn.Linear(in_features=hidden, out_features=out_features)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def one_step(model, x, y, loss_fn, optimizer):
    output = model(x)
    loss = loss_fn(output, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


class Gaussian_blobs(Dataset):
    def __init__(self, points):
        coords_a = torch.randn(points, 2) + torch.tensor([-2.0, -2.0])
        coords_b = torch.randn(points, 2) + torch.tensor([2.0, 2.0])

        x = torch.cat([coords_a, coords_b])
        y = torch.cat([
            torch.zeros(points, dtype=torch.long),
            torch.ones(points, dtype=torch.long)
        ])

        perm = torch.randperm(2 * points)

        self.x = x[perm]
        self.y = y[perm]

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


def get_train_and_validation(ratio, dataset):
    split = int(ratio * len(dataset))
    train_set, val_set = random_split(dataset, [split, len(dataset) - split])
    return train_set, val_set


def get_accuracy(model, loader):
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        correct += (model(x).argmax(dim=1) == y).sum().item()
        total += len(y)
    return correct / total


def start_train(epochs, points, batch_size):
    dataset = Gaussian_blobs(points)

    train_set, val_set = get_train_and_validation(0.8, dataset)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size)
    print(f"Batches per epoch: {len(train_loader)}")

    model = MLP(2, 8, 2)
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, weight_decay=1e-3)

    for _ in range(epochs):
        model.train()
        for coords, types in train_loader:
            one_step(model, coords, types, loss_fn, optimizer)

    print(f"Final train accuracy: {get_accuracy(model, train_loader):.2f}")
    print(f"Final validation accuracy: {get_accuracy(model, val_loader):.2f}")
