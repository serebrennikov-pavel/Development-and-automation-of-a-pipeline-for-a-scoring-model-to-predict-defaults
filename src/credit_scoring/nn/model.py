"""Архитектура нейросетевой модели (MLP) для предсказания вероятности дефолта."""

import torch
from torch import nn


class DefaultRiskMLP(nn.Module):
    """Многослойный перцептрон для бинарной классификации дефолта.

    Я реализовал прямой проход, который возвращает вероятность дефолта в диапазоне 0..1.
    Метод logits оставил отдельно, чтобы обучать сеть через BCEWithLogitsLoss без
    потери численной устойчивости.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (128, 64),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dims = tuple(int(dim) for dim in hidden_dims)
        self.dropout = float(dropout)

        layers: list[nn.Module] = []
        previous = self.input_dim
        for hidden in self.hidden_dims:
            layers.extend(
                [
                    nn.Linear(previous, hidden),
                    nn.BatchNorm1d(hidden),
                    nn.ReLU(),
                    nn.Dropout(self.dropout),
                ]
            )
            previous = hidden
        layers.append(nn.Linear(previous, 1))
        self.network = nn.Sequential(*layers)

    def logits(self, features: torch.Tensor) -> torch.Tensor:
        """Я возвращаю сырые логиты до сигмоиды для функции потерь."""
        return self.network(features)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Я возвращаю вероятность дефолта по каждому объекту батча."""
        return torch.sigmoid(self.logits(features))

    def config(self) -> dict:
        """Я отдаю описание архитектуры для сохранения в checkpoint и metadata."""
        return {
            "input_dim": self.input_dim,
            "hidden_dims": list(self.hidden_dims),
            "dropout": self.dropout,
        }


def load_nn_checkpoint(path, device: str = "cpu") -> DefaultRiskMLP:
    """Я загружаю сохранённый checkpoint нейросети и перевожу модель в режим eval."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})
    model = DefaultRiskMLP(
        input_dim=config["input_dim"],
        hidden_dims=tuple(config.get("hidden_dims", (128, 64))),
        dropout=float(config.get("dropout", 0.2)),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model
