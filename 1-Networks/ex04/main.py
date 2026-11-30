from dataloader import start_train
import torch


def main():
    torch.manual_seed(5)
    start_train(30, 100, 20)


if __name__ == "__main__":
    main()
