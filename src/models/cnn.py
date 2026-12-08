import torch.nn as nn
import torch

# *** Conv2d output dimensions ***
# height_out = (height_in + 2*padding - dilation*(kernel_size - 1) - 1)/stride + 1
# width_out = (width_in + 2*padding - dilation*(kernel_size - 1) - 1)/stride + 1
# weights_out = height_out * width_out * channels_out
#
# With values: strid = 1, padding = 0, dilation = 1
# height_out = height_in - kernel_size + 1
# width_out = width_in - kernel_size + 1
#
# *** MaxPool2d output dimensions ***
# height_out = (height_in + 2*padding - dilation*(kernel_size - 1) - 1)/stride + 1
# width_out = (width_in + 2*padding - dilation*(kernel_size - 1) - 1)/stride + 1
# weights_out = height_out * width_out * channels_out
#
# With values: strid = 2, padding = 0, dilation = 1
# height_out = (height_in - kernel_size)/2 + 1
# width_out = (width_in - kernel_size)/2 + 1

class CNN(nn.Module):
    def __init__(self, num_classes=10):
        super(CNN, self).__init__()
        self.stream_forward = nn.Sequential(
            # input shape: (batch_size, 3, 224, 224)
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=3, padding=1),
            # output shape: (batch_size, 64, 224, 224)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            # output shape: (batch_size, 64, 112, 112)
            nn.Conv2d(in_channels=32, out_channels=128, kernel_size=3, padding=1),
            # output shape: (batch_size, 128, 112, 112)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            # output shape: (batch_size, 128, 56, 56)
            nn.Flatten(),
            nn.Linear(in_features=128*56*56, out_features=128),
            nn.ReLU(),
            nn.Linear(in_features=128, out_features=64),
            nn.ReLU(),
            nn.Linear(in_features=64, out_features=num_classes)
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