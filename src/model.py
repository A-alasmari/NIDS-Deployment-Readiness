"""Lightweight model, feature preprocessing and temperature scaling."""
import json

import numpy as np
import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, n_in, n_out, hidden=(256, 128, 64), dropout=0.2):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Preprocessor:
    """Signed log1p (tames heavy-tailed flow statistics) then z-score.
    Fitted on the source training split only and reused unchanged on every target."""

    def fit(self, df, features):
        self.features = list(features)
        z = self._log(df[self.features].to_numpy(np.float64))
        self.mean = z.mean(0)
        self.std = z.std(0) + 1e-6
        return self

    @staticmethod
    def _log(x):
        return np.sign(x) * np.log1p(np.abs(x))

    def transform(self, df):
        z = self._log(df[self.features].to_numpy(np.float64))
        return ((z - self.mean) / self.std).astype(np.float32)

    def save(self, path):
        json.dump({"features": self.features, "mean": self.mean.tolist(), "std": self.std.tolist()},
                  open(path, "w"), indent=1)

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        p = cls()
        p.features, p.mean, p.std = d["features"], np.array(d["mean"]), np.array(d["std"])
        return p


def fit_temperature(logits, y):
    """Post-hoc temperature scaling (Guo et al., 2017): minimize NLL on held-out data."""
    logits = torch.as_tensor(logits, dtype=torch.float64)
    y = torch.as_tensor(np.array(y))
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(logits / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp())


@torch.no_grad()
def predict_logits(model, X, batch=8192):
    model.eval()
    out = [model(torch.from_numpy(X[i:i + batch])) for i in range(0, len(X), batch)]
    return torch.cat(out).numpy()
