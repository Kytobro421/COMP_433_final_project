from torch import nn
from kymatio.torch import Scattering2D

from experiment import run, parser


# Fixed scattering transform (J=2, L=8) + linear classifier ("S+LL" in Gauthier et al.)
# Output: 3 colour channels x 81 scattering channels x 8 x 8 = 15,552 features
def make_scattering():

    return nn.Sequential(
        Scattering2D(J=2, shape=(32, 32), L=8),
        nn.Flatten(),
        nn.BatchNorm1d(3 * 81 * 8 * 8),
        nn.Linear(3 * 81 * 8 * 8, 2)
    )


if __name__ == "__main__":

    args = parser().parse_args()

    args.method = "scattering"

    run(args, model_factory=make_scattering)
