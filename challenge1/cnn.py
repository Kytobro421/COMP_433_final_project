
import torch
from torch import nn

from experiment_update1 import run, parser


class CNN(nn.Module):

    def __init__(self, filters=16):
        super().__init__()

        #first convolution layer
        self.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=filters,
            kernel_size=3,
            padding=1
        )

        #2nd conv layer
        self.conv2 = nn.Conv2d(
            in_channels=filters,
            out_channels=filters * 2,
            kernel_size=3,
            padding=1
        )

        #activation
        self.relu = nn.ReLU()

        #pooling
        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

        #classification layer
        self.fc = nn.Linear(filters * 2 * 8 * 8, 2)

    def forward(self, x):

        #1st convolution block
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)

        #2nd convolutional block
        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)

        x = torch.flatten(x, start_dim=1)

        #classification scores
        x = self.fc(x)

        return x


#create CNN
def make_cnn(filters=16):

    return CNN(filters)


#run experiment with CNN
if __name__ == "__main__":

    config = parser()
    config.add_argument("--filters", type=int, default=16)

    args = config.parse_args()

    args.method = f"cnn_filters{args.filters}"

    run(args, model_factory=lambda: make_cnn(args.filters))
