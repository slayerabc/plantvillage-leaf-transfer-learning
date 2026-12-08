import torch.nn as nn
import torch

class CNN(nn.Module):
    def __init__(self, num_classes=10):
        super(CNN, self).__init__()
        self.stream_forward = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Flatten(),
            nn.Linear(in_features=64 * 7 * 7, out_features=128),
            nn.ReLU(),
            nn.Linear(in_features=128, out_features=num_classes)
        )

    def forward(self, x):
        logits = self.stream_forward(x)
        return logits

    @staticmethod
    def load_model(device, *, load_model=True, epoch=1):
        model = CNN().to(device)

        if load_model:
            try:
                path_check_point = f"models/checkpoint_epoch{epoch}.pth"
                check_point = torch.load(
                    path_check_point,
                    weights_only=True,
                    map_location=device
                )

                model.load_state_dict(check_point["model_state_dict"])

                print("Load model successfully!!")
            except FileNotFoundError:
                print("Initialize model successfully!!")

        return model