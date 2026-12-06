import json
import time
import matplotlib.pyplot as plt
from collections import deque

FILE = "checkpoints/stage_b_29m/metrics.jsonl"

plt.ion()
fig, ax = plt.subplots(figsize=(12, 6))

while True:
    steps, losses = [], []

    with open(FILE) as f:
        for line in f:
            try:
                d = json.loads(line)
                if d.get("type") == "train":
                    steps.append(d["step"])
                    losses.append(d["loss"])
            except (ValueError, KeyError):
                continue

    ax.clear()

    if steps:
        window = 100
        smooth = [
            sum(losses[max(0, i-window+1):i+1]) /
            len(losses[max(0, i-window+1):i+1])
            for i in range(len(losses))
        ]

        ax.plot(steps, losses, alpha=0.2, label="Raw loss")
        ax.plot(steps, smooth, linewidth=2, label="100-step moving average")

        ax.set_title(f"Continuum Embedding V1 — Training Loss | Step {steps[-1]}")
        ax.set_xlabel("Training step")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid(True)

    plt.tight_layout()
    plt.pause(0.1)
    time.sleep(10)
