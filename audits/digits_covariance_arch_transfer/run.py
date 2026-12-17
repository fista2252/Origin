import json, platform, time
import numpy as np
import torch
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

PROTOCOL = {
    "dataset": "sklearn.datasets.load_digits",
    "split_seed": 20261217,
    "teacher_seeds": [8117, 8123, 8129],
    "architecture": "64 -> 48 bias-free linear -> ReLU -> 10 linear",
    "updates": 150,
    "optimizer": "full-batch Adam, lr=0.01",
    "budgets": [12, 24],
    "methods": ["isotropic_gaussian", "empirical_full", "empirical_128", "random", "magnitude"],
    "primary_metric": "heldout_teacher_logit_nmse",
    "secondary_metric": "heldout_accuracy",
}

def gaussian_relu_gram(W):
    norms = np.linalg.norm(W, axis=1)
    dot = W @ W.T
    denom = np.maximum(norms[:, None] * norms[None, :], 1e-300)
    cosine = np.clip(dot / denom, -1.0, 1.0)
    angle = np.arccos(cosine)
    return denom * (np.sin(angle) + (np.pi - angle) * cosine) / (2.0 * np.pi)

def greedy_select(G, V, k):
    residual = G @ V
    diagonal = np.diag(G).copy()
    L = np.zeros((len(G), k), dtype=np.float64)
    selected = []
    for j in range(k):
        score = np.sum(residual * residual, axis=1) / np.maximum(diagonal, 1e-15)
        if selected:
            score[selected] = -np.inf
        idx = int(np.argmax(score))
        selected.append(idx)
        denom = np.sqrt(max(diagonal[idx], 1e-15))
        col = (G[:, idx] - L[:, :j] @ L[idx, :j]) / denom
        L[:, j] = col
        residual -= col[:, None] * (residual[idx] / denom)
        diagonal = np.maximum(diagonal - col * col, 0.0)
    return np.asarray(selected, dtype=int)

def ridge_readout(G_source, V, selected):
    A = G_source[np.ix_(selected, selected)]
    ridge = 1e-8 * max(float(np.trace(A)) / len(selected), 1e-12)
    return np.linalg.solve(A + ridge * np.eye(len(selected)), G_source[selected, :] @ V)

def run():
    torch.set_num_threads(1)
    X, y = load_digits(return_X_y=True)
    train_idx, test_idx = train_test_split(
        np.arange(len(y)), test_size=0.25, random_state=PROTOCOL["split_seed"], stratify=y
    )
    scaler = StandardScaler().fit(X[train_idx])
    X_train = scaler.transform(X[train_idx]).astype(np.float32)
    X_test = scaler.transform(X[test_idx]).astype(np.float32)
    train_tensor = torch.tensor(X_train)
    labels = torch.tensor(y[train_idx], dtype=torch.long)
    rows, teachers = [], []
    started = time.perf_counter()

    for seed in PROTOCOL["teacher_seeds"]:
        torch.manual_seed(seed)
        model = torch.nn.Sequential(
            torch.nn.Linear(64, 48, bias=False),
            torch.nn.ReLU(),
            torch.nn.Linear(48, 10),
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        for _ in range(PROTOCOL["updates"]):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(train_tensor), labels)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            teacher_logits = model(torch.tensor(X_test)).numpy()
        teacher_accuracy = accuracy_score(y[test_idx], teacher_logits.argmax(axis=1))
        W = model[0].weight.detach().numpy().astype(np.float64)
        V = model[2].weight.detach().numpy().T.astype(np.float64)
        output_bias = model[2].bias.detach().numpy().astype(np.float64)
        H_train = np.maximum(X_train.astype(np.float64) @ W.T, 0.0)
        H_test = np.maximum(X_test.astype(np.float64) @ W.T, 0.0)
        G_source = H_train.T @ H_train / len(H_train)
        rng = np.random.default_rng(seed + 500)
        subset_idx = rng.choice(len(H_train), 128, replace=False)
        G_128 = H_train[subset_idx].T @ H_train[subset_idx] / len(subset_idx)
        G_iso = gaussian_relu_gram(W)
        normalization = max(float(np.mean((teacher_logits - teacher_logits.mean(0)) ** 2)), 1e-12)
        teachers.append({"seed": seed, "teacher_accuracy": float(teacher_accuracy)})

        for budget in PROTOCOL["budgets"]:
            selections = {
                "isotropic_gaussian": greedy_select(G_iso, V, budget),
                "empirical_full": greedy_select(G_source, V, budget),
                "empirical_128": greedy_select(G_128, V, budget),
                "random": rng.choice(48, budget, replace=False),
                "magnitude": np.argsort(-np.linalg.norm(W, axis=1))[:budget],
            }
            for method, selected in selections.items():
                # Identical source-input teacher-logit ridge reconstruction for every selector.
                coefficients = ridge_readout(G_source, V, selected)
                predictions = H_test[:, selected] @ coefficients + output_bias
                rows.append({
                    "seed": seed,
                    "budget": budget,
                    "method": method,
                    "heldout_accuracy": float(accuracy_score(y[test_idx], predictions.argmax(axis=1))),
                    "teacher_logit_nmse": float(np.mean((predictions - teacher_logits) ** 2) / normalization),
                    "selected_indices": selected.tolist(),
                })

    return {
        "protocol": PROTOCOL,
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__, "sklearn": sklearn.__version__,
            "torch_threads": torch.get_num_threads(),
        },
        "train_examples": int(len(train_idx)),
        "test_examples": int(len(test_idx)),
        "teachers": teachers,
        "rows": rows,
        "wall_seconds": time.perf_counter() - started,
    }

if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
