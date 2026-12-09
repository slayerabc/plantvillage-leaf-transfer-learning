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
    def __init__(self, num_classes=39, in_channels=3):
        super(CNN, self).__init__()
        self.stream_forward = nn.Sequential(
            # input shape: (batch_size, 3, 128, 128)
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # output shape: (batch_size, 16, 64, 64)
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # output shape: (batch_size, 32, 32, 32)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # output shape: (batch_size, 64, 16, 16)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # output shape: (batch_size, 128, 8, 8)
            nn.AdaptiveAvgPool2d(1),
            # output shape: (batch_size, 128, 1, 1)
            nn.Flatten(),
            # output shape: (batch_size, 128)
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
            # output shape: (batch_size, num_classes)
        )

    def forward(self, x):
        logits = self.stream_forward(x)
        return logits

def load_checkpoint(model, path, device):
    ckpt = torch.load(path, weights_only=True, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model