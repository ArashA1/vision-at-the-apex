import torch

from vision_at_the_apex.tensor_ops.nearest_neighbor import NearestNeighborClassifier
from vision_at_the_apex.tensor_ops.tensor_ops import PyTorchBasics
from vision_at_the_apex.tensor_ops.weather_forecast import WeatherForecast


def test_vectorized_tensor_ops() -> None:
    if hasattr(torch.jit, "script"):
        assert torch.jit.script(PyTorchBasics) is not None

    x1 = torch.arange(10, dtype=torch.float32)
    assert torch.equal(PyTorchBasics.make_it_pytorch_1(x1), torch.tensor([0.0, 3.0, 6.0, 9.0]))
    assert torch.equal(PyTorchBasics.make_it_pytorch_8(torch.tensor([1.0, 2.0, 3.0])), torch.tensor([1.0, 3.0, 6.0]))

    x3 = torch.tensor([[[1.0, 5.0, 2.0], [4.0, 0.0, 3.0]]])
    assert torch.equal(PyTorchBasics.make_it_pytorch_2(x3), torch.tensor([[5.0, 4.0]]))
    assert torch.equal(PyTorchBasics.make_it_pytorch_3(torch.tensor([3, 1, 2, 1])), torch.tensor([1, 2, 3]))
    assert int(PyTorchBasics.make_it_pytorch_4(torch.tensor([1.0, 3.0]), torch.tensor([1.0, 2.5, 4.0])).item()) == 2

    x2 = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    assert torch.equal(PyTorchBasics.make_it_pytorch_5(x2), torch.tensor([[1.0, 3.0], [2.0, 4.0]]))
    assert torch.equal(PyTorchBasics.make_it_pytorch_6(x2), torch.tensor([1.0, 4.0]))
    assert torch.equal(PyTorchBasics.make_it_pytorch_7(x2), torch.tensor([2.0, 3.0]))
    assert torch.equal(PyTorchBasics.make_it_pytorch_9(x2), torch.tensor([[1.0, 3.0], [4.0, 10.0]]))
    assert torch.equal(
        PyTorchBasics.make_it_pytorch_10(x2, torch.tensor(3.0)),
        torch.tensor([[0.0, 0.0], [3.0, 4.0]]),
    )
    assert torch.equal(
        PyTorchBasics.make_it_pytorch_11(x2, torch.tensor(3.0)),
        torch.tensor([[0, 0], [0, 1]]),
    )
    assert torch.equal(PyTorchBasics.make_it_pytorch_12(x2, x2 >= 3.0), torch.tensor([3.0, 4.0]))
    assert torch.equal(
        PyTorchBasics.make_it_pytorch_extra_1(torch.tensor([1.0, 4.0]), torch.tensor([6.0, 10.0])),
        torch.tensor([3.0, 2.0, 4.0]),
    )
    count = PyTorchBasics.make_it_pytorch_extra_2(
        torch.tensor([1.0, 2.0, 5.0]),
        torch.tensor([2.0001, 9.0, 1.0002]),
    )
    assert int(count.item()) == 2


def test_nearest_neighbor_and_weather_forecast() -> None:
    knn = NearestNeighborClassifier(
        [[0.0, 0.0], [1.0, 1.0], [10.0, 10.0]],
        [0.0, 2.0, 10.0],
    )
    point, label = knn.get_nearest_neighbor(torch.tensor([0.9, 1.1]))
    assert torch.allclose(point, torch.tensor([1.0, 1.0]))
    assert float(label.item()) == 2.0
    assert abs(float(knn.knn_regression(torch.tensor([0.5, 0.5]), k=2).item()) - 1.0) < 1e-5

    readings = [
        [10.0] * 10,
        [20.0] * 10,
        [5.0] * 9 + [30.0],
    ]
    wf = WeatherForecast(readings)
    mins, maxs = wf.find_min_and_max_per_day()
    assert torch.allclose(mins, torch.tensor([10.0, 20.0, 5.0]))
    assert torch.allclose(maxs, torch.tensor([10.0, 20.0, 30.0]))
    assert float(wf.find_the_largest_drop().item()) < 0.0
    assert float(wf.find_the_most_extreme_day()[2].item()) == 30.0
    assert int(wf.what_day_is_this_from(torch.tensor([19.5] * 10)).item()) == 1
