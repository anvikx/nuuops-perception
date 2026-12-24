"""Runs the real server program with a network that needs no weights file.

It prints the PyTorch thread count of each scan, as the inference thread sees it.
"""

import torch

from nuuops_perception.rpc import main as program
from synthetic_room import FixedNetwork


class ThreadCountNetwork(FixedNetwork):
    """Finds nobody and prints how many threads it can use."""

    def __call__(self, cutouts, memory):
        print(torch.get_num_threads(), flush=True)  # noqa: T201  # The test reads the output.
        return super().__call__(cutouts, memory)


class LoaderWithoutWeights:
    """Stands in for DrSpaamLoader."""

    def __init__(self, weights_path):
        assert weights_path.is_file()

    def load(self):
        return ThreadCountNetwork({})


if __name__ == "__main__":
    # The default of PyTorch can be the count that the server selects, which would hide a
    # server that selects none.
    torch.set_num_threads(1)
    program.DrSpaamLoader = LoaderWithoutWeights
    program.main()
