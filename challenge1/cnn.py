
import torch
from torch import nn

from experiment import run, parser


# Baseline CNN architecture
class CNN(nn.Module):

    def __init__(self):
        super().__init__()

        # First convolutional layer
        self.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=16,
            kernel_size=3,
            padding=1
        )

        # Second convolutional layer
        self.conv2 = nn.Conv2d(
            in_channels=16,
            out_channels=32,
            kernel_size=3,
            padding=1
        )

        # Activation function
        self.relu = nn.ReLU()

        # Pooling layer
        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

        # Classification layer
        self.fc = nn.Linear(32 * 8 * 8, 2)

    def forward(self, x):

        # First convolutional block
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)

        # Second convolutional block
        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)

        # Flatten the feature maps
        x = torch.flatten(x, start_dim=1)

        # Generate classification scores
        x = self.fc(x)

        return x


# Create a fresh CNN
def make_cnn():

    return CNN()


# Run the experiment using the CNN
if __name__ == "__main__":

    args = parser().parse_args()

    args.method = "cnn"

    run(args, model_factory=make_cnn)
