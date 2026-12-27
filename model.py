"""两层隐藏层的 ReLU 全连接网络、交叉熵、Focal Loss 与 Adam。"""
import numpy as np


class MLP:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        sizes = (784, 64, 32, 10)
        self.params = []
        for fan_in, fan_out in zip(sizes, sizes[1:]):
            weight = rng.standard_normal((fan_in, fan_out), dtype=np.float32)
            weight *= np.sqrt(2 / fan_in)
            self.params.extend((weight, np.zeros(fan_out, dtype=np.float32)))

    def forward(self, x):
        w1, b1, w2, b2, w3, b3 = self.params
        h1 = np.maximum(x @ w1 + b1, 0)
        h2 = np.maximum(h1 @ w2 + b2, 0)
        return h2 @ w3 + b3, (x, h1, h2)

    def backward(self, delta, activations):
        x, h1, h2 = activations
        delta2 = (delta @ self.params[4].T) * (h2 > 0)
        delta1 = (delta2 @ self.params[2].T) * (h1 > 0)
        return [
            x.T @ delta1, delta1.sum(axis=0),
            h1.T @ delta2, delta2.sum(axis=0),
            h2.T @ delta, delta.sum(axis=0),
        ]


def loss_gradient(logits, labels, strategy, weights, gamma):
    """返回平均损失与对原始 logits 的梯度。Focal 使用 alpha=1。"""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    normalizer = exp.sum(axis=1, keepdims=True)
    probs = exp / normalizer
    rows = np.arange(len(labels))
    correct_prob = probs[rows, labels]
    ce = np.log(normalizer[:, 0]) - shifted[rows, labels]
    loss_factor = gradient_factor = np.ones_like(ce)
    if strategy == 'weighted_ce':
        loss_factor = gradient_factor = weights[labels]
    if strategy == 'focal_loss' and gamma:
        gap = 1 - correct_prob
        loss_factor = gap ** gamma
        gradient_factor = loss_factor + gamma * ce * correct_prob * gap ** (gamma - 1)
    probs[rows, labels] -= 1
    return float(np.mean(loss_factor * ce)), probs * (gradient_factor / len(labels))[:, None]


class Adam:
    def __init__(self, params, lr):
        self.params = params
        self.lr = lr
        self.first = [np.zeros_like(p) for p in params]
        self.second = [np.zeros_like(p) for p in params]
        self.step = 0

    def update(self, gradients):
        self.step += 1
        first_scale = 1 - 0.9 ** self.step
        second_scale = 1 - 0.999 ** self.step
        for param, m, v, grad in zip(self.params, self.first, self.second, gradients):
            m *= 0.9
            m += 0.1 * grad
            v *= 0.999
            v += 0.001 * grad ** 2
            param -= self.lr * (m / first_scale) / (np.sqrt(v / second_scale) + 1e-8)
