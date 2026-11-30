
import torch
from torch.utils.data import Dataset, DataLoader


class MLP(torch.nn.Module):
    def __init__(self, in_features: int, hidden: int, out_features: int):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_features=in_features, out_features=hidden),
            torch.nn.ReLU(),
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


def get_train_and_validation(ratio, x, y):
    split = int(ratio * len(x))
    x_train, y_train = x[:split], y[:split]
    x_val, y_val = x[split:], y[split:]
    return x_train, y_train, x_val, y_val


def start_train(epochs, points):
    dataset = Gaussian_blobs(points)
    dataloader = DataLoader(dataset, batch_size=10, shuffle=True)
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    model = MLP(2, 8, 2)
    for coords, types in dataloader:
        print(f"{coords} is in {types}")




