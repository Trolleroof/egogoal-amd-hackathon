"""Train and run a tiny supervised goalie-to-shot policy from MuJoCo labels.

Each label is the best action from `goalie_demo.search_action`, whose candidate
outcomes are real MuJoCo rollouts. This is supervised learning, not RL.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from goalie_demo import search_action
from retarget_penalty import GOALIE_X_LIMIT, OUTPUT_DIR

DATA_PATH = OUTPUT_DIR / "goalie_policy_data.npz"
MODEL_PATH = OUTPUT_DIR / "goalie_policy.pt"


def make_data(count: int) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(-GOALIE_X_LIMIT, GOALIE_X_LIMIT, count, dtype=np.float32)
    labels = []
    for index, goalie_x in enumerate(xs):
        action, _, _ = search_action(float(goalie_x), seed=0)
        labels.append([action[key] for key in ("lane_x", "power", "tempo", "yaw")])
        print(f"label {index + 1}/{count}: goalie={goalie_x:+.2f} {json.dumps(action)}")
    y = np.asarray(labels, dtype=np.float32)
    np.savez(DATA_PATH, goalie_x=xs[:, None], action=y)
    return xs[:, None], y


def train(count: int = 25, epochs: int = 1200) -> None:
    import torch

    x, y = make_data(count)
    x_mean, x_std = x.mean(0), x.std(0).clip(1e-6)
    y_mean, y_std = y.mean(0), y.std(0).clip(1e-6)
    model = torch.nn.Sequential(torch.nn.Linear(1, 16), torch.nn.Tanh(), torch.nn.Linear(16, 4))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    tx = torch.tensor((x - x_mean) / x_std)
    ty = torch.tensor((y - y_mean) / y_std)
    for _ in range(epochs):
        loss = torch.nn.functional.mse_loss(model(tx), ty)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    torch.save({"state": model.state_dict(), "x_mean": torch.tensor(x_mean), "x_std": torch.tensor(x_std),
                "y_mean": torch.tensor(y_mean), "y_std": torch.tensor(y_std)}, MODEL_PATH)
    with torch.no_grad():
        assert float(torch.nn.functional.mse_loss(model(tx), ty)) < 0.08
    print(json.dumps({"samples": count, "model": str(MODEL_PATH), "loss": float(loss)}))


def predict(goalie_x: float) -> dict:
    import torch

    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model = torch.nn.Sequential(torch.nn.Linear(1, 16), torch.nn.Tanh(), torch.nn.Linear(16, 4))
    model.load_state_dict(checkpoint["state"])
    x = torch.tensor([[np.clip(goalie_x, -GOALIE_X_LIMIT, GOALIE_X_LIMIT)]], dtype=torch.float32)
    with torch.no_grad():
        y = model((x - checkpoint["x_mean"]) / checkpoint["x_std"])
    lane, power, tempo, yaw = (y[0] * checkpoint["y_std"] + checkpoint["y_mean"]).tolist()
    # Keep inference inside the search envelope used to create its labels.
    return {"lane_x": float(np.clip(lane, -1.42, 1.42)), "power": float(np.clip(power, 0.90, 1.18)),
            "tempo": float(np.clip(tempo, 0.78, 1.12)), "yaw": float(np.clip(yaw, -0.16, 0.16))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--samples", type=int, default=25)
    parser.add_argument("--goalie-x", type=float)
    args = parser.parse_args()
    if args.train:
        train(args.samples)
    elif args.goalie_x is not None:
        print(json.dumps(predict(args.goalie_x)))
    else:
        parser.error("use --train or --goalie-x")


if __name__ == "__main__":
    main()
