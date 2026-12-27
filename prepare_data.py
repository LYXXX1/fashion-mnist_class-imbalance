"""校验官方 Fashion-MNIST IDX 原件并复现课程数据划分。"""
import argparse
import csv
import gzip
import hashlib
import json
import struct
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
NAMES = ["T-shirt/top","Trouser","Pullover","Dress","Coat","Sandal","Shirt","Sneaker","Bag","Ankle boot"]
PLOT_NAMES = ["T恤/上衣","裤子","套头衫","连衣裙","外套","凉鞋","衬衫","运动鞋","包","短靴"]

DATA = ROOT / "data" / "fashion"
SOURCE = "https://github.com/zalandoresearch/fashion-mnist"
OFFICIAL_MD5 = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}


def load_idx(path, expected_shape):
    """复用此函数可以按官方顺序读取真实图像和标签。"""
    expected_magic = 0x0800 + len(expected_shape)
    with gzip.open(path, "rb") as stream:
        header = stream.read(4 * (1 + len(expected_shape)))
        magic, *shape = struct.unpack(">" + "I" * (1 + len(expected_shape)), header)
        payload = stream.read()
    if magic != expected_magic or tuple(shape) != expected_shape:
        raise ValueError(f"IDX header mismatch: {path.name}")
    if len(payload) != int(np.prod(expected_shape)):
        raise ValueError(f"IDX length mismatch: {path.name}")
    return np.frombuffer(payload, dtype=np.uint8).reshape(expected_shape)


def verify_official_data():
    checks = {}
    for filename, expected in OFFICIAL_MD5.items():
        path = DATA / filename
        actual = hashlib.md5(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Official MD5 mismatch: {filename}")
        checks[filename] = {"md5": actual, "bytes": path.stat().st_size}
    load_idx(DATA / "train-images-idx3-ubyte.gz", (60_000, 28, 28))
    load_idx(DATA / "t10k-images-idx3-ubyte.gz", (10_000, 28, 28))
    train = load_idx(DATA / "train-labels-idx1-ubyte.gz", (60_000,))
    test = load_idx(DATA / "t10k-labels-idx1-ubyte.gz", (10_000,))
    return train, test, checks


def count_labels(labels, indices):
    return np.bincount(labels[indices], minlength=10)

def build_splits(train_labels, test_labels):
    rng = np.random.default_rng(CONFIG["split_seed"])
    pools, validation = {}, []
    for c in range(10):
        indices = rng.permutation(np.flatnonzero(train_labels == c))
        n_val = CONFIG["validation_per_class"]
        required = n_val + max(
            cfg["majority_per_class"] if c in CONFIG["majority_classes"] else cfg["minority_per_class"]
            for cfg in CONFIG["conditions"].values()
        )
        if len(indices) < required:
            raise ValueError(f"Class {c} has insufficient training examples")
        validation.extend(indices[:n_val])
        pools[c] = indices[n_val:]
    splits = {"val": np.asarray(sorted(validation), dtype=np.int64)}
    splits["train_pool"] = np.sort(np.concatenate(list(pools.values())))
    groups = set(CONFIG["majority_classes"])
    for key, cfg in CONFIG["conditions"].items():
        selected = []
        for c in range(10):
            n = cfg["majority_per_class"] if c in groups else cfg["minority_per_class"]
            selected.extend(pools[c][:n])
        splits[f"train_{key}"] = np.asarray(sorted(selected), dtype=np.int64)
    splits["test_full"] = np.arange(len(test_labels), dtype=np.int64)
    rng_test = np.random.default_rng(CONFIG["test_subset_seed"])
    aux = CONFIG["auxiliary_test_IR5"]
    aux_idx = []
    for c in range(10):
        candidates = rng_test.permutation(np.flatnonzero(test_labels == c))
        n = aux["majority_per_class"] if c in groups else aux["minority_per_class"]
        if len(candidates) < n:
            raise ValueError(f"Class {c} has insufficient test examples")
        aux_idx.extend(candidates[:n])
    splits["test_IR5_aux"] = np.asarray(sorted(aux_idx), dtype=np.int64)
    return splits

def verify(splits, train_labels, test_labels):
    expected = CONFIG["validation_per_class"]
    assert len(np.unique(splits["val"])) == len(splits["val"])
    assert count_labels(train_labels, splits["val"]).tolist() == [expected] * 10
    assert np.intersect1d(splits["val"], splits["train_pool"]).size == 0
    assert np.array_equal(np.union1d(splits["val"], splits["train_pool"]), np.arange(len(train_labels)))
    assert count_labels(train_labels, splits["train_pool"]).tolist() == [len(train_labels) // 10 - expected] * 10
    groups = set(CONFIG["majority_classes"])
    for key, cfg in CONFIG["conditions"].items():
        indices = splits[f"train_{key}"]
        counts = [cfg["majority_per_class"] if c in groups else cfg["minority_per_class"] for c in range(10)]
        assert len(indices) == CONFIG["train_per_condition"] == sum(counts)
        assert len(np.unique(indices)) == len(indices)
        assert np.intersect1d(indices, splits["val"]).size == 0
        assert np.isin(indices, splits["train_pool"]).all()
        assert max(counts) == int(key[2:]) * min(counts)
        assert count_labels(train_labels, indices).tolist() == counts
    test_full = splits["test_full"]
    assert len(test_full) == len(test_labels)
    assert np.array_equal(test_full, np.arange(len(test_labels)))
    aux = CONFIG["auxiliary_test_IR5"]
    assert count_labels(test_labels, splits["test_IR5_aux"]).tolist() == [
        aux["majority_per_class"] if c in groups else aux["minority_per_class"] for c in range(10)
    ]
    assert len(np.unique(splits["test_IR5_aux"])) == len(splits["test_IR5_aux"])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true", help="Only test index logic with artificial labels; no results files are written.")
    args = parser.parse_args()
    if args.self_test:
        # Synthetic *labels only* to validate splitting. Never actual training/evaluation.
        train_labels = np.repeat(np.arange(10), 6000)
        test_labels = np.repeat(np.arange(10), 1000)
        a = build_splits(train_labels, test_labels)
        verify(a, train_labels, test_labels)
        b = build_splits(train_labels, test_labels)
        assert all(np.array_equal(a[k], b[k]) for k in a)
        print("PASS: index logic, size, class counts, disjoint validation, deterministic split.")
        print("Synthetic label-only unit test; NO Fashion-MNIST experiment or performance result.")
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from font_config import configure_chinese_font
    configure_chinese_font()

    train_labels, test_labels, checks = verify_official_data()
    assert np.bincount(train_labels, minlength=10).tolist() == [6000] * 10
    assert np.bincount(test_labels, minlength=10).tolist() == [1000] * 10
    splits = build_splits(train_labels, test_labels)
    verify(splits, train_labels, test_labels)
    out = ROOT/"results"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/"split_indices.npz", **splits)
    groups = set(CONFIG["majority_classes"])
    rows = []
    for key, split in splits.items():
        labels = test_labels if key.startswith("test_") else train_labels
        counts = count_labels(labels, split)
        for c, n in enumerate(counts):
            rows.append({"split": key, "class_id": c, "class_name": NAMES[c], "group": "majority_group" if c in groups else "minority_group", "count": int(n)})
    with (out/"class_counts.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, sharey=True)
    fig.subplots_adjust(top=.86, bottom=.16, left=.09, right=.98, hspace=.52)
    fig.suptitle("Fashion-MNIST 训练集类别分布", x=.09, y=.965, ha="left", fontsize=19, weight="bold")
    palette = ["#245E85", "#B56D16"]
    fig.legend(
        handles=[Patch(color=palette[0], label="预设多数类"), Patch(color=palette[1], label="预设少数类")],
        loc="upper left", bbox_to_anchor=(.083, .925), frameon=False, ncol=2,
    )
    for ax, key in zip(axes, CONFIG["conditions"]):
        counts = count_labels(train_labels, splits[f"train_{key}"])
        bars = ax.bar(range(10), counts, color=[palette[0] if c in groups else palette[1] for c in range(10)], width=.63)
        ax.bar_label(bars, labels=[f"{n:,}" for n in counts], padding=3, fontsize=8)
        ax.set_title(f"不平衡比例 {key[2:]}:1   |   训练样本数 {sum(counts):,}", loc="left", fontsize=12, weight="bold")
        ax.set_ylabel("样本数量（张）")
        ax.set_ylim(0, 1420)
        ax.set_yticks([0, 400, 800, 1200])
        ax.grid(axis="y", color="#DFE5EB", linewidth=.65)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#87939E")
    axes[-1].set_xticks(range(10), [f"{i}  {name}" for i, name in enumerate(PLOT_NAMES)], rotation=25, ha="right")
    axes[-1].set_xlabel("Fashion-MNIST 类别")
    fig.savefig(out / "class_distribution.png", dpi=200)
    plt.close(fig)

    split_counts = {}
    for key, split in splits.items():
        labels = test_labels if key.startswith("test_") else train_labels
        split_counts[key] = {"n": len(split), "per_class": count_labels(labels, split).tolist()}
    index_digest = hashlib.sha256((out / "split_indices.npz").read_bytes()).hexdigest()
    report = {
        "source": SOURCE,
        "source_files": checks,
        "splits": split_counts,
        "split_seed": CONFIG["split_seed"],
        "test_subset_seed": CONFIG["test_subset_seed"],
        "train_validation_overlap": {key: 0 for key in CONFIG["conditions"]},
        "split_indices_sha256": index_digest,
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
    }
    (out / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for key, split in splits.items():
        print(key, "n =", len(split), "counts =", count_labels(test_labels if key.startswith("test_") else train_labels, split).tolist())
    print("PASS: actual dataset split and class-count validation. Saved results/split_indices.npz, class_counts.csv and class_distribution.png.")
    print("No training or test performance evaluation has been performed.")

if __name__ == "__main__":
    main()
