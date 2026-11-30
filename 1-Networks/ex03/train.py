
import torch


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


def create_dataset(points: int):
    coords_a = torch.randn(points, 2) + torch.tensor([-2.0, -2.0])
    coords_b = torch.randn(points, 2) + torch.tensor([2.0, 2.0])

    x = torch.cat([coords_a, coords_b])
    y = torch.cat([torch.zeros(points, dtype=torch.long),
                   torch.ones(points, dtype=torch.long)])
    perm = torch.randperm(2 * points)
    return x[perm], y[perm]


def get_train_and_validation(ratio, x, y):
    split = int(ratio * len(x))
    x_train, y_train = x[:split], y[:split]
    x_val, y_val = x[split:], y[split:]
    return x_train, y_train, x_val, y_val


def start_train(epochs, points):
    x, y = create_dataset(points)
    x_train, y_train, x_val, y_val = get_train_and_validation(0.8, x, y)

    model = MLP(2, 8, 2)
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    for epoch in range(epochs + 1):
        model.train()
        loss = one_step(model, x_train, y_train, loss_fn, optimizer)
        if epoch % 10 == 0:
            print(f"Epoch {epoch} | loss: {loss:.4f}")

    model.eval()
    pred = model(x_val)
    val_acc = (pred.argmax(dim=1) == y_val).float().mean().item()
    print("Validation accuracy:", val_acc)
