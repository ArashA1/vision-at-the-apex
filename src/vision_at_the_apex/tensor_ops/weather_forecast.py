from typing import Tuple

import torch


class WeatherForecast:
    def __init__(self, data_raw: list[list[float]]):
        """
        You are given a list of 10 weather measurements per day.
        Save the data as a PyTorch (num_days, 10) tensor,
        where the first dimension represents the day,
        and the second dimension represents the measurements.
        """
        self.data = torch.as_tensor(data_raw).view(-1, 10)

    def find_min_and_max_per_day(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Find the max and min temperatures per day

        Returns:
            min_per_day: tensor of size (num_days,)
            max_per_day: tensor of size (num_days,)
        """
        return torch.min(self.data, dim=1).values, torch.max(self.data, dim=1).values

    def find_the_largest_drop(self) -> torch.Tensor:
        """
        Find the largest change in day over day average temperature.
        This should be a negative number.

        Returns:
            tensor of a single value, the difference in temperature
        """
        return torch.min(torch.diff(torch.mean(self.data, dim=1)))

    def find_the_most_extreme_day(self) -> torch.Tensor:
        """
        For each day, find the measurement that differs the most from the day's average temperature

        Returns:
            tensor with size (num_days,)
        """
        idx = torch.argmax(torch.abs(self.data - torch.mean(self.data, dim=1, keepdim=True)), dim=1)
        return self.data[torch.arange(self.data.shape[0]), idx]
        
    def max_last_k_days(self, k: int) -> torch.Tensor:
        """
        Find the maximum temperature over the last k days

        Returns:
            tensor of size (k,)
        """
        return torch.max(self.data[-k:], dim=1).values

    def predict_temperature(self, k: int) -> torch.Tensor:
        """
        From the dataset, predict the temperature of the next day.
        The prediction will be the average of the temperatures over the past k days.

        Args:
            k: int, number of days to consider

        Returns:
            tensor of a single value, the predicted temperature
        """
        return torch.mean(self.data[-k:])

    def what_day_is_this_from(self, t: torch.FloatTensor) -> torch.LongTensor:
        """Return the index of the day with minimum L1 distance to measurement vector t."""
        return torch.argmin(torch.sum(torch.abs(self.data - t), dim=1))
