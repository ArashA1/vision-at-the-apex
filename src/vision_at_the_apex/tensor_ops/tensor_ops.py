import torch


class PyTorchBasics:
    """Vectorized, loop-free PyTorch tensor primitives."""

    @staticmethod
    def make_it_pytorch_1(x: torch.Tensor) -> torch.Tensor:
        """Return every 3rd element of a 1D tensor."""
        return x[::3]

    @staticmethod
    def make_it_pytorch_2(x: torch.Tensor) -> torch.Tensor:
        """Return the maximum value along the last dimension of a 3D tensor."""
        return torch.max(x, dim=2).values

    @staticmethod
    def make_it_pytorch_3(x: torch.Tensor) -> torch.Tensor:
        """Return the sorted unique elements of a tensor."""
        return torch.unique(x)

    @staticmethod
    def make_it_pytorch_4(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Count elements in y strictly greater than the mean of x."""
        return torch.sum(y > torch.mean(x))

    @staticmethod
    def make_it_pytorch_5(x: torch.Tensor) -> torch.Tensor:
        """Return the transpose of a 2D tensor."""
        return x.T

    @staticmethod
    def make_it_pytorch_6(x: torch.Tensor) -> torch.Tensor:
        """Return the main diagonal (top-left to bottom-right) of a 2D tensor."""
        return torch.diagonal(x)

    @staticmethod
    def make_it_pytorch_7(x: torch.Tensor) -> torch.Tensor:
        """Return the anti-diagonal (top-right to bottom-left) of a 2D tensor."""
        return torch.diagonal(torch.flip(x, dims=(1,)))

    @staticmethod
    def make_it_pytorch_8(x: torch.Tensor) -> torch.Tensor:
        """Return the cumulative sum of a 1D tensor."""
        return torch.cumsum(x, dim=0)

    @staticmethod
    def make_it_pytorch_9(x: torch.Tensor) -> torch.Tensor:
        """Return the 2D prefix sum (integral image) of a 2D tensor."""
        return torch.cumsum(torch.cumsum(x, dim=0), dim=1)

    @staticmethod
    def make_it_pytorch_10(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Clamp elements strictly less than scalar c to zero."""
        return torch.where(x < c, torch.zeros_like(x), x)

    @staticmethod
    def make_it_pytorch_11(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Return a (2, n) tensor of row/column indices where x < c."""
        return torch.nonzero(x < c).T

    @staticmethod
    def make_it_pytorch_12(x: torch.Tensor, m: torch.BoolTensor) -> torch.Tensor:
        """Return the elements of x selected by boolean mask m."""
        return x[m]

    @staticmethod
    def make_it_pytorch_extra_1(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Return consecutive differences of the concatenated 1D tensors [x, y]."""
        return torch.diff(torch.cat((x, y)))

    @staticmethod
    def make_it_pytorch_extra_2(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Count elements in x within 1e-3 of at least one element in y."""
        return torch.sum(torch.any(torch.abs(x[:, None] - y[None, :]) < 1e-3, dim=1))
