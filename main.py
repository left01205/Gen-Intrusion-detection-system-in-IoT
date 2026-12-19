import os
import re
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    roc_auc_score,
)
from tqdm import tqdm

# ---------------------------------------------------------------------------
# 0. Config — Tuned for Max Speed on RTX 4060 + 16 GB RAM
# ---------------------------------------------------------------------------
DATA_DIR = "Datasets"  # <-- Folder containing your 7 CSV files
TARGET_COL = "Attack_Category"
DROP_COLS = [TARGET_COL, "Source_File"]

# Class filtering rules
MIN_CLASS_SUPPORT = 1000
EXCLUDE_CLASSES = {"poisoning"}

# Regex to flag potentially leaking columns during audit
SUSPECT_LEAK_PATTERN = re.compile(
    r"(label|attack|target|class|category|subcat|source|file|ip|addr|mac|port|time|date|stamp|id|seq|flow_id|saddr|daddr|sport|dport)",
    re.IGNORECASE,
)

CSV_FILES = [
    os.path.join(DATA_DIR, "Master_Intrusion_Dataset_1.csv"),
    os.path.join(DATA_DIR, "Master_Intrusion_Dataset_2.csv"),
    os.path.join(DATA_DIR, "Master_Intrusion_Dataset_3.csv"),
    os.path.join(DATA_DIR, "Master_Intrusion_Dataset_4.csv"),
    os.path.join(DATA_DIR, "Master_Intrusion_Dataset_5.csv"),
    os.path.join(DATA_DIR, "Master_Intrusion_Dataset_11.csv"),
    os.path.join(DATA_DIR, "Master_Intrusion_Dataset_12.csv"),
]

CACHE_DIR = "cached_10m_balanced_60_20_20"
OUT_DIR = "paper_figures"
SAVE_DIR = os.path.join(OUT_DIR, "saved_values")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(SAVE_DIR, exist_ok=True)

MAX_TOTAL_SAMPLES = 10_000_000
SCAN_CHUNK_SIZE = 200_000

# 60% Train / 20% Val / 20% Test
TRAIN_SIZE = 0.6
VAL_SIZE = 0.2
TEST_SIZE = 0.2
RANDOM_SEED = 42

BATCH_SIZE = 8192
EPOCHS = 50
ENERGY_REG_WEIGHT = 1e-3

torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))


# ---------------------------------------------------------------------------
# 1. Regex Label Normalization, Feature Intersection & Class Filter Helpers
# ---------------------------------------------------------------------------
def normalize_label_regex(raw_label: str) -> str:
    s = str(raw_label).strip().lower()
    s = re.sub(r"^(gotham|bot[\s_-]*iot|medbiot|mu[\s_-]*iot)[\s_-]+", "", s)
    s = re.sub(r"[\s_-]+(part|shard)?\d+$", "", s)
    s = re.sub(r"[_\-/.,:;()\[\]]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    patterns = [
        (r"^(normal|benign|legitimate|clean)$", "normal"),
        (r".*\bcoap\b.*\bamplif\w*\b.*", "coap amplificator"),
        (r".*\bddos\b.*", "ddos"),
        (r".*\bdos\b.*", "dos"),
        (r".*(port[\s]*scan|os[\s]*fingerprint|recon\w*|service[\s]*scan|\bscan\b).*", "reconnaissance"),
        (r".*(mirai|botnet|bashlite|gafgyt).*", "botnet"),
        (r".*(theft|exfil\w*|keylog\w*).*", "data theft"),
        (r".*(brute|credential|dict\w*).*", "brute force"),
        (r".*(spoof\w*|arp|mitm).*", "spoofing mitm"),
        (r".*(inject\w*|xss|sql).*", "injection"),
    ]
    for pat, canon in patterns:
        if re.fullmatch(pat, s):
            return canon
    return s


def get_common_feature_columns(file_list):
    common_cols, first_order = None, []
    for f in file_list:
        cols = pd.read_csv(f, nrows=0).columns.tolist()
        if common_cols is None:
            common_cols, first_order = set(cols), cols
        else:
            common_cols &= set(cols)
    return [c for c in first_order if c in common_cols and c not in DROP_COLS]


def filter_cached_classes(X_tr, y_tr, X_va, y_va, X_te, y_te, class_names, min_support, exclude_set):
    """Drop excluded classes and classes with total support < min_support, then remap labels to 0..K-1."""
    total_counts = (
        np.bincount(y_tr, minlength=len(class_names))
        + np.bincount(y_va, minlength=len(class_names))
        + np.bincount(y_te, minlength=len(class_names))
    )

    kept_old_ids, dropped_info = [], []
    for idx, name in enumerate(class_names):
        name_l = name.strip().lower()
        if name_l in exclude_set or "poison" in name_l or total_counts[idx] < min_support:
            dropped_info.append((name, int(total_counts[idx])))
        else:
            kept_old_ids.append(idx)

    if dropped_info:
        print(f"Dropped {len(dropped_info)} class(es): {dropped_info}")
    else:
        print("No classes needed to be dropped.")

    old_to_new = {old_id: new_id for new_id, old_id in enumerate(kept_old_ids)}
    new_class_names = [class_names[old_id] for old_id in kept_old_ids]

    def _apply_filter(X_arr, y_arr):
        mask = np.isin(y_arr, kept_old_ids)
        X_f = X_arr[mask]
        y_f = np.array([old_to_new[int(v)] for v in y_arr[mask]], dtype=np.int64)
        return X_f, y_f

    X_tr, y_tr = _apply_filter(X_tr, y_tr)
    X_va, y_va = _apply_filter(X_va, y_va)
    X_te, y_te = _apply_filter(X_te, y_te)
    return X_tr, y_tr, X_va, y_va, X_te, y_te, new_class_names


def run_leakage_audit(X_tr_t, X_te_t, feature_names, data_on_gpu):
    """Audit feature names, constant features, and sampled exact Train-Test duplicates."""
    print("\n--- Data Leakage Audit ---")
    suspect_cols = [c for c in feature_names if SUSPECT_LEAK_PATTERN.search(c)]
    print(f"1. Suspicious feature columns ({len(suspect_cols)}): {suspect_cols}")

    feat_std = X_tr_t.std(dim=0).cpu().numpy() if data_on_gpu else X_tr_t.std(dim=0).numpy()
    const_cols = [feature_names[i] for i, s in enumerate(feat_std) if s < 1e-6]
    print(f"2. Constant / dead features ({len(const_cols)}): {const_cols}")

    def _row_hashes(arr, max_rows=200_000):
        sub = arr[:max_rows]
        if isinstance(sub, torch.Tensor):
            sub = sub.cpu().numpy()
        sub = np.ascontiguousarray(np.round(sub, 5))
        return set(sub.view(np.dtype((np.void, sub.dtype.itemsize * sub.shape[1]))).ravel().tolist())

    tr_h = _row_hashes(X_tr_t)
    te_h = _row_hashes(X_te_t)
    overlap = len(tr_h & te_h)
    pct = (overlap / max(len(te_h), 1)) * 100.0
    print(f"3. Exact Train-Test duplicate rows (first 200k each): {overlap:,} ({pct:.2f}% of test sample)")
    print("--------------------------\n")


# ---------------------------------------------------------------------------
# 2. Load Cached Arrays (or Build Once if Missing) + Filter Low-Support Classes
# ---------------------------------------------------------------------------
meta_path = os.path.join(CACHE_DIR, "meta.json")
X_tr_path = os.path.join(CACHE_DIR, "X_train.npy")
y_tr_path = os.path.join(CACHE_DIR, "y_train.npy")
X_va_path = os.path.join(CACHE_DIR, "X_val.npy")
y_va_path = os.path.join(CACHE_DIR, "y_val.npy")
X_te_path = os.path.join(CACHE_DIR, "X_test.npy")
y_te_path = os.path.join(CACHE_DIR, "y_test.npy")

if not (
    os.path.exists(meta_path)
    and os.path.exists(X_tr_path)
    and os.path.exists(X_va_path)
    and os.path.exists(X_te_path)
):
    feature_names = get_common_feature_columns(CSV_FILES)
    print(f"Found {len(feature_names)} common features. Pass 1/3: counting classes...")

    counts = {}
    for f in tqdm(CSV_FILES, desc="Counting classes"):
        for chunk in pd.read_csv(f, usecols=[TARGET_COL], dtype=str, chunksize=SCAN_CHUNK_SIZE):
            vc = chunk[TARGET_COL].dropna().map(normalize_label_regex).value_counts()
            for cls, cnt in vc.items():
                counts[cls] = counts.get(cls, 0) + int(cnt)

    filtered_counts = {
        cls: cnt for cls, cnt in counts.items()
        if cls.strip().lower() not in EXCLUDE_CLASSES
        and "poison" not in cls.strip().lower()
        and cnt >= MIN_CLASS_SUPPORT
    }
    dropped = {cls: cnt for cls, cnt in counts.items() if cls not in filtered_counts}
    print(f"Dropped {len(dropped)} class(es): {dropped}")
    counts = filtered_counts

    sorted_classes = sorted(counts.items(), key=lambda x: x[1])
    caps, rem_budget, rem_cls = {}, MAX_TOTAL_SAMPLES, len(sorted_classes)
    for cls, cnt in sorted_classes:
        alloc = min(cnt, rem_budget // rem_cls)
        caps[cls] = alloc
        rem_budget -= alloc
        rem_cls -= 1
    keep_probs = {c: caps[c] / counts[c] for c in counts if counts[c] > 0}

    le = LabelEncoder()
    le.fit(sorted(counts.keys()))
    class_names = list(le.classes_)
    num_classes = len(class_names)
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    print(f"Pass 2/3: extracting balanced ~{sum(caps.values()):,} rows (60/20/20) & fitting scaler...")
    scaler = StandardScaler()
    X_tr_chunks, y_tr_chunks = [], []
    X_va_chunks, y_va_chunks = [], []
    X_te_chunks, y_te_chunks = [], []
    use_cols = feature_names + [TARGET_COL]

    rng = np.random.default_rng(RANDOM_SEED)
    train_cutoff = TRAIN_SIZE
    val_cutoff = TRAIN_SIZE + VAL_SIZE

    for f in tqdm(CSV_FILES, desc="Extracting CSVs"):
        for chunk in pd.read_csv(f, usecols=use_cols, chunksize=SCAN_CHUNK_SIZE, low_memory=False):
            y_clean = chunk[TARGET_COL].fillna("").astype(str).map(normalize_label_regex).values
            p_keep = np.array([keep_probs.get(c, 0.0) for c in y_clean], dtype=np.float32)
            mask = (rng.random(len(chunk)) < p_keep) & (y_clean != "")
            if not mask.any():
                continue

            y_idx = np.array([class_to_idx.get(v, -1) for v in y_clean[mask]], dtype=np.int64)
            X_df = chunk.loc[mask, feature_names].apply(pd.to_numeric, errors="coerce").fillna(0.0)
            X_vals = np.nan_to_num(X_df.values, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

            r_split = rng.random(len(y_idx))
            is_train = r_split < train_cutoff
            is_val = (r_split >= train_cutoff) & (r_split < val_cutoff)
            is_test = r_split >= val_cutoff

            if is_train.any():
                scaler.partial_fit(X_vals[is_train])
                X_tr_chunks.append(X_vals[is_train])
                y_tr_chunks.append(y_idx[is_train])
            if is_val.any():
                X_va_chunks.append(X_vals[is_val])
                y_va_chunks.append(y_idx[is_val])
            if is_test.any():
                X_te_chunks.append(X_vals[is_test])
                y_te_chunks.append(y_idx[is_test])

    print("Pass 3/3: concatenating, scaling, and saving binary cache...")
    X_train = scaler.transform(np.concatenate(X_tr_chunks, axis=0)).astype(np.float32)
    y_train = np.concatenate(y_tr_chunks, axis=0)
    del X_tr_chunks, y_tr_chunks

    X_val = scaler.transform(np.concatenate(X_va_chunks, axis=0)).astype(np.float32)
    y_val = np.concatenate(y_va_chunks, axis=0)
    del X_va_chunks, y_va_chunks

    X_test = scaler.transform(np.concatenate(X_te_chunks, axis=0)).astype(np.float32)
    y_test = np.concatenate(y_te_chunks, axis=0)
    del X_te_chunks, y_te_chunks

    np.save(X_tr_path, X_train)
    np.save(y_tr_path, y_train)
    np.save(X_va_path, X_val)
    np.save(y_va_path, y_val)
    np.save(X_te_path, X_test)
    np.save(y_te_path, y_test)
    joblib.dump(scaler, os.path.join(SAVE_DIR, "standard_scaler.joblib"))
    joblib.dump(le, os.path.join(SAVE_DIR, "label_encoder.joblib"))
    with open(meta_path, "w") as f:
        json.dump({"feature_names": feature_names, "class_names": class_names}, f)
else:
    print("Loading cached binary arrays & applying class filter...")
    with open(meta_path, "r") as f:
        meta = json.load(f)
    feature_names = meta["feature_names"]
    class_names = meta["class_names"]

    X_train = np.load(X_tr_path)
    y_train = np.load(y_tr_path)
    X_val = np.load(X_va_path)
    y_val = np.load(y_va_path)
    X_test = np.load(X_te_path)
    y_test = np.load(y_te_path)

    X_train, y_train, X_val, y_val, X_test, y_test, class_names = filter_cached_classes(
        X_train, y_train, X_val, y_val, X_test, y_test,
        class_names, min_support=MIN_CLASS_SUPPORT, exclude_set=EXCLUDE_CLASSES
    )
    num_classes = len(class_names)

    le = LabelEncoder()
    le.fit(class_names)
    joblib.dump(le, os.path.join(SAVE_DIR, "label_encoder.joblib"))

print(f"Ready: Train={X_train.shape}, Val={X_val.shape}, Test={X_test.shape}, Classes={num_classes}")

est_vram_gb = (X_train.nbytes + X_val.nbytes + X_test.nbytes) / (1024 ** 3)
print(f"Dataset size in float32: {est_vram_gb:.2f} GB")
if device.type == "cuda" and est_vram_gb < 5.0:
    X_train_t = torch.from_numpy(X_train).to(device)
    y_train_t = torch.from_numpy(y_train).to(device)
    X_val_t = torch.from_numpy(X_val).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)
    X_test_t = torch.from_numpy(X_test).to(device)
    y_test_t = torch.from_numpy(y_test).to(device)
    del X_train, y_train, X_val, y_val, X_test, y_test
    DATA_ON_GPU = True
    print("Loaded ENTIRE filtered dataset into GPU VRAM for zero-copy training!")
else:
    X_train_t = torch.from_numpy(X_train)
    y_train_t = torch.from_numpy(y_train)
    X_val_t = torch.from_numpy(X_val)
    y_val_t = torch.from_numpy(y_val)
    X_test_t = torch.from_numpy(X_test)
    y_test_t = torch.from_numpy(y_test)
    DATA_ON_GPU = False

# Run Leakage Audit before training
run_leakage_audit(X_train_t, X_test_t, feature_names, DATA_ON_GPU)


# ---------------------------------------------------------------------------
# 3. Upgraded Energy-Based Model
# ---------------------------------------------------------------------------
class FeatureStyleMix(nn.Module):
    def __init__(self, p=0.5, alpha=0.3, eps=1e-6):
        super().__init__()
        self.p, self.alpha, self.eps = p, alpha, eps

    def forward(self, x):
        if not self.training or torch.rand(1).item() > self.p or x.size(0) < 2:
            return x
        mu = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, keepdim=True) + self.eps
        lam = torch.distributions.Beta(self.alpha, self.alpha).sample().to(x.device)
        perm = torch.randperm(x.size(0), device=x.device)
        mu_mix = lam * mu + (1.0 - lam) * x[perm].mean(dim=0, keepdim=True)
        std_mix = lam * std + (1.0 - lam) * (x[perm].std(dim=0, keepdim=True) + self.eps)
        return ((x - mu) / std) * std_mix + mu_mix


class FeatureGate(nn.Module):
    def __init__(self, dim, reduction=4):
        super().__init__()
        hidden = max(dim // reduction, 16)
        self.gate = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, dim), nn.Sigmoid()
        )

    def forward(self, x):
        return x * (2.0 * self.gate(x))


class ResEnergyBlock(nn.Module):
    def __init__(self, dim, dropout=0.25):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            spectral_norm(nn.Linear(dim, dim * 2)),
            nn.SiLU(),
            nn.Dropout(dropout),
            spectral_norm(nn.Linear(dim * 2, dim)),
            nn.Dropout(dropout * 0.5),
        )
        self.gate = FeatureGate(dim)

    def forward(self, x):
        return x + self.gate(self.block(x))


class EnergyClassifier(nn.Module):
    def __init__(self, input_dim, num_classes, hidden_dim=256, num_blocks=3, dropout=0.25, temperature=1.0):
        super().__init__()
        self.temperature = temperature
        self.style_mix = FeatureStyleMix(p=0.5, alpha=0.3)
        self.input_gate = FeatureGate(input_dim)
        self.input_proj = nn.Sequential(
            nn.LayerNorm(input_dim), spectral_norm(nn.Linear(input_dim, hidden_dim)), nn.SiLU()
        )
        self.blocks = nn.ModuleList([ResEnergyBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.bottleneck = nn.Sequential(
            spectral_norm(nn.Linear(hidden_dim, hidden_dim // 2)), nn.SiLU(), nn.LayerNorm(hidden_dim // 2)
        )
        self.energy_head = spectral_norm(nn.Linear(hidden_dim // 2, num_classes))

    def forward(self, x):
        x = self.input_gate(self.style_mix(x))
        h = self.input_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.energy_head(self.bottleneck(self.out_norm(h)))

    def free_energy(self, x):
        energies = self.forward(x)
        return -self.temperature * torch.logsumexp(-energies / self.temperature, dim=1)


model = EnergyClassifier(input_dim=len(feature_names), num_classes=num_classes).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
scaler_amp = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

# ---------------------------------------------------------------------------
# 4. Ultra-Fast Direct-Tensor Training Loop (Train + Val)
# ---------------------------------------------------------------------------
history = {"epoch": [], "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
best_val_loss = float("inf")
best_ckpt_path = os.path.join(SAVE_DIR, "ebm_best_checkpoint.pt")
n_train, n_val, n_test = X_train_t.size(0), X_val_t.size(0), X_test_t.size(0)

for epoch in range(EPOCHS):
    model.train()
    perm = torch.randperm(n_train, device=X_train_t.device)
    train_loss_sum, train_correct = 0.0, 0

    for start in range(0, n_train, BATCH_SIZE):
        idx = perm[start : start + BATCH_SIZE]
        bx = X_train_t[idx] if DATA_ON_GPU else X_train_t[idx].to(device, non_blocking=True)
        by = y_train_t[idx] if DATA_ON_GPU else y_train_t[idx].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            energies = model(bx)
            nll_loss = F.cross_entropy(-energies, by)
            energy_reg = (energies ** 2).mean()
            loss = nll_loss + ENERGY_REG_WEIGHT * energy_reg

        scaler_amp.scale(loss).backward()
        scaler_amp.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler_amp.step(optimizer)
        scaler_amp.update()

        bs = bx.size(0)
        train_loss_sum += loss.item() * bs
        train_correct += (torch.argmin(energies, dim=1) == by).sum().item()

    scheduler.step()
    avg_train_loss = train_loss_sum / n_train
    train_acc = (train_correct / n_train) * 100.0

    # Validation pass (20% split)
    model.eval()
    val_loss_sum, val_correct = 0.0, 0
    with torch.no_grad():
        for start in range(0, n_val, BATCH_SIZE * 2):
            bx = X_val_t[start : start + BATCH_SIZE * 2]
            by = y_val_t[start : start + BATCH_SIZE * 2]
            if not DATA_ON_GPU:
                bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                energies = model(bx)
                loss = F.cross_entropy(-energies, by) + ENERGY_REG_WEIGHT * (energies ** 2).mean()
            bs = bx.size(0)
            val_loss_sum += loss.item() * bs
            val_correct += (torch.argmin(energies, dim=1) == by).sum().item()

    avg_val_loss = val_loss_sum / n_val
    val_acc = (val_correct / n_val) * 100.0

    history["epoch"].append(epoch + 1)
    history["train_loss"].append(avg_train_loss)
    history["val_loss"].append(avg_val_loss)
    history["train_acc"].append(train_acc)
    history["val_acc"].append(val_acc)

    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "input_dim": len(feature_names),
                "num_classes": num_classes,
                "class_names": class_names,
                "feature_names": feature_names,
                "val_loss": float(avg_val_loss),
                "val_acc": float(val_acc),
            },
            best_ckpt_path,
        )

    print(
        f"Epoch [{epoch+1:02d}/{EPOCHS}] | "
        f"Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f} | "
        f"Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%"
    )

history_df = pd.DataFrame(history)
history_df.to_csv(os.path.join(SAVE_DIR, "training_history.csv"), index=False)


# ---------------------------------------------------------------------------
# 5. Final Held-Out Test Evaluation (20% Test Split Using Best Checkpoint)
# ---------------------------------------------------------------------------
print("\nEvaluating best checkpoint on held-out 20% Test split...")
best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
model.load_state_dict(best_ckpt["model_state_dict"])
model.eval()

test_targets, test_preds, test_probs, test_raw_energies, test_free_energies = [], [], [], [], []
with torch.no_grad():
    for start in tqdm(range(0, n_test, BATCH_SIZE * 2), desc="Evaluating"):
        bx = X_test_t[start : start + BATCH_SIZE * 2]
        by = y_test_t[start : start + BATCH_SIZE * 2]
        if not DATA_ON_GPU:
            bx = bx.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            energies = model(bx)
        energies_f = energies.float()
        preds = torch.argmin(energies_f, dim=1)
        probs = F.softmax(-energies_f, dim=1)
        f_energy = -torch.logsumexp(-energies_f, dim=1)

        test_targets.append(by.cpu().numpy())
        test_preds.append(preds.cpu().numpy())
        test_probs.append(probs.cpu().numpy())
        test_raw_energies.append(energies_f.cpu().numpy())
        test_free_energies.append(f_energy.cpu().numpy())

y_test = np.concatenate(test_targets)
y_pred = np.concatenate(test_preds)
y_probs = np.concatenate(test_probs)
raw_energies = np.concatenate(test_raw_energies)
free_energies = np.concatenate(test_free_energies)

accuracy = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

print(f"\nBest Epoch: {best_ckpt['epoch']} | Val Loss: {best_ckpt['val_loss']:.4f} | Val Acc: {best_ckpt['val_acc']:.2f}%")
print(f"Final Test Accuracy: {accuracy * 100:.2f}% | Macro F1: {macro_f1:.4f} | Weighted F1: {weighted_f1:.4f}\n")

labels_range = list(range(num_classes))
report_dict = classification_report(
    y_test, y_pred, labels=labels_range, target_names=class_names, output_dict=True, zero_division=0
)
report_df = pd.DataFrame(report_dict).transpose()
report_df.to_csv(os.path.join(SAVE_DIR, "classification_report_test.csv"))
print("Classification Report:")
print(classification_report(y_test, y_pred, labels=labels_range, target_names=class_names, zero_division=0))

cm_raw = confusion_matrix(y_test, y_pred, labels=labels_range)
cm_norm = confusion_matrix(y_test, y_pred, labels=labels_range, normalize="true") * 100.0
cm_norm = np.nan_to_num(cm_norm, nan=0.0)
pd.DataFrame(cm_raw, index=class_names, columns=class_names).to_csv(
    os.path.join(SAVE_DIR, "confusion_matrix_counts.csv")
)
pd.DataFrame(cm_norm, index=class_names, columns=class_names).to_csv(
    os.path.join(SAVE_DIR, "confusion_matrix_normalized.csv")
)

y_test_bin = label_binarize(y_test, classes=np.arange(num_classes))
fpr, tpr, roc_auc = {}, {}, {}
precision, recall, pr_auc = {}, {}, {}

for i in range(num_classes):
    fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_probs[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])
    precision[i], recall[i], _ = precision_recall_curve(y_test_bin[:, i], y_probs[:, i])
    pr_auc[i] = average_precision_score(y_test_bin[:, i], y_probs[:, i])

fpr["micro"], tpr["micro"], _ = roc_curve(y_test_bin.ravel(), y_probs.ravel())
roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
precision["micro"], recall["micro"], _ = precision_recall_curve(y_test_bin.ravel(), y_probs.ravel())
pr_auc["micro"] = average_precision_score(y_test_bin, y_probs, average="micro")

all_fpr = np.unique(np.concatenate([fpr[i] for i in range(num_classes)]))
mean_tpr = np.zeros_like(all_fpr)
for i in range(num_classes):
    mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
mean_tpr /= num_classes
fpr["macro"], tpr["macro"] = all_fpr, mean_tpr
roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])
pr_auc["macro"] = average_precision_score(y_test_bin, y_probs, average="macro")

normal_indices = [i for i, c in enumerate(class_names) if c.strip().lower() == "normal"]
energy_auroc = None
if normal_indices:
    is_attack = ~np.isin(y_test, normal_indices)
    if len(np.unique(is_attack)) == 2:
        energy_auroc = float(roc_auc_score(is_attack.astype(int), free_energies))

np.savez_compressed(
    os.path.join(SAVE_DIR, "evaluation_arrays.npz"),
    y_test=y_test,
    y_pred=y_pred,
    y_probs=y_probs,
    raw_energies=raw_energies,
    free_energies=free_energies,
    cm_raw=cm_raw,
    cm_norm=cm_norm,
    fpr_micro=fpr["micro"],
    tpr_micro=tpr["micro"],
    fpr_macro=fpr["macro"],
    tpr_macro=tpr["macro"],
    precision_micro=precision["micro"],
    recall_micro=recall["micro"],
)

joblib.dump(
    {
        "class_names": class_names,
        "fpr": fpr,
        "tpr": tpr,
        "roc_auc": roc_auc,
        "precision": precision,
        "recall": recall,
        "pr_auc": pr_auc,
    },
    os.path.join(SAVE_DIR, "roc_pr_curves.joblib"),
)

summary_metrics = {
    "best_epoch": int(best_ckpt["epoch"]),
    "best_val_loss": float(best_ckpt["val_loss"]),
    "best_val_acc": float(best_ckpt["val_acc"]),
    "test_accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
    "weighted_f1": float(weighted_f1),
    "roc_auc_micro": float(roc_auc["micro"]),
    "roc_auc_macro": float(roc_auc["macro"]),
    "pr_auc_micro": float(pr_auc["micro"]),
    "pr_auc_macro": float(pr_auc["macro"]),
    "free_energy_anomaly_auroc": energy_auroc,
    "num_classes": int(num_classes),
    "num_features": int(len(feature_names)),
    "train_samples": int(n_train),
    "val_samples": int(n_val),
    "test_samples": int(n_test),
    "final_train_loss": float(history["train_loss"][-1]),
    "final_val_loss": float(history["val_loss"][-1]),
}
with open(os.path.join(SAVE_DIR, "summary_metrics.json"), "w", encoding="utf-8") as f:
    json.dump(summary_metrics, f, indent=4)


# ---------------------------------------------------------------------------
# 6. Publication-Quality Research Paper Plots (600-DPI PNG + Vector PDF)
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.linewidth": 0.8,
})

def save_figure(fig, filename_stem):
    fig.savefig(os.path.join(OUT_DIR, f"{filename_stem}.pdf"), format="pdf", bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, f"{filename_stem}.png"), format="png", dpi=600, bbox_inches="tight")
    plt.close(fig)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=300)
ax1.plot(history_df["epoch"], history_df["train_loss"], label="Training Loss", color="#1f4e78", linewidth=1.8)
ax1.plot(history_df["epoch"], history_df["val_loss"], label="Validation Loss", color="#c00000", linestyle="--", linewidth=1.8)
ax1.set_title("(a) Energy Regularized NLL Loss Convergence", fontweight="bold")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.grid(True, linestyle="--", alpha=0.5)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(frameon=False)

ax2.plot(history_df["epoch"], history_df["train_acc"], label="Training Accuracy", color="#1f4e78", linewidth=1.8)
ax2.plot(history_df["epoch"], history_df["val_acc"], label="Validation Accuracy", color="#2e75b6", linestyle="--", linewidth=1.8)
ax2.set_title("(b) Classification Accuracy Progression", fontweight="bold")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy (%)")
ax2.grid(True, linestyle="--", alpha=0.5)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.legend(frameon=False, loc="lower right")
plt.tight_layout()
save_figure(fig, "fig1_learning_curves")

fig_dim = max(9.5, num_classes * 0.45)
annot_size = 6.5 if num_classes > 15 else 8.5
fig, ax = plt.subplots(figsize=(fig_dim, fig_dim * 0.88), dpi=300)
sns.heatmap(
    cm_norm,
    annot=True,
    fmt=".1f",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
    cbar_kws={"label": "Recall / Row-Normalized Percentage (%)", "shrink": 0.8},
    annot_kws={"size": annot_size},
    linewidths=0.3,
    linecolor="#e0e0e0",
    ax=ax,
)
ax.set_title("Normalized Multi-Class Confusion Matrix (%)", fontweight="bold", pad=12)
ax.set_xlabel("Predicted Attack Category", fontweight="bold", labelpad=8)
ax.set_ylabel("True Attack Category", fontweight="bold", labelpad=8)
plt.xticks(rotation=40, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
save_figure(fig, "fig2_confusion_matrix")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=300)
for i in range(num_classes):
    ax1.plot(fpr[i], tpr[i], color="#b0b0b0", alpha=0.35, linewidth=0.8)
ax1.plot(fpr["micro"], tpr["micro"], label=f"Micro-Average ROC (AUC = {roc_auc['micro']:.4f})", color="#1f4e78", linewidth=2.0)
ax1.plot(fpr["macro"], tpr["macro"], label=f"Macro-Average ROC (AUC = {roc_auc['macro']:.4f})", color="#c00000", linestyle="--", linewidth=2.0)
ax1.plot([0, 1], [0, 1], "k:", linewidth=1.0, label="Random Classifier")
ax1.set_title("(a) One-vs-Rest ROC Curves", fontweight="bold")
ax1.set_xlabel("False Positive Rate (FPR)")
ax1.set_ylabel("True Positive Rate (TPR)")
ax1.grid(True, linestyle="--", alpha=0.5)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(frameon=False, loc="lower right")

for i in range(num_classes):
    ax2.plot(recall[i], precision[i], color="#b0b0b0", alpha=0.35, linewidth=0.8)
ax2.plot(recall["micro"], precision["micro"], label=f"Micro-Average PR (AP = {pr_auc['micro']:.4f})", color="#1f4e78", linewidth=2.0)
ax2.axhline(pr_auc["macro"], color="#c00000", linestyle="--", linewidth=1.6, label=f"Macro-Average AP = {pr_auc['macro']:.4f}")
ax2.set_title("(b) Multi-Class Precision-Recall Curves", fontweight="bold")
ax2.set_xlabel("Recall")
ax2.set_ylabel("Precision")
ax2.set_ylim([0.0, 1.05])
ax2.grid(True, linestyle="--", alpha=0.5)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.legend(frameon=False, loc="lower left")
plt.tight_layout()
save_figure(fig, "fig3_roc_pr_curves")

class_metrics_df = report_df.loc[class_names].sort_values("f1-score", ascending=True)
y_pos = np.arange(len(class_metrics_df))
bar_h = 0.26
fig, ax = plt.subplots(figsize=(8.5, max(5.5, num_classes * 0.32)), dpi=300)
ax.barh(y_pos - bar_h, class_metrics_df["precision"], height=bar_h, label="Precision", color="#1f4e78")
ax.barh(y_pos, class_metrics_df["recall"], height=bar_h, label="Recall", color="#5b9bd5")
ax.barh(y_pos + bar_h, class_metrics_df["f1-score"], height=bar_h, label="F1-Score", color="#ed7d31")
ax.set_yticks(y_pos)
ax.set_yticklabels(class_metrics_df.index)
ax.set_xlim(0, 1.08)
ax.set_xlabel("Score")
ax.set_title("Per-Class Detection Performance (Sorted by F1-Score)", fontweight="bold", pad=10)
ax.grid(axis="x", linestyle="--", alpha=0.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, loc="lower right")
plt.tight_layout()
save_figure(fig, "fig4_per_class_metrics")

if energy_auroc is not None:
    is_attack = ~np.isin(y_test, normal_indices)
    benign_energy = free_energies[~is_attack]
    attack_energy = free_energies[is_attack]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=300)
    sns.kdeplot(benign_energy, fill=True, color="#1f4e78", alpha=0.45, linewidth=1.8, label="Benign / Normal Traffic", ax=ax)
    sns.kdeplot(attack_energy, fill=True, color="#c00000", alpha=0.40, linewidth=1.8, label="Malicious Attack Traffic", ax=ax)
    ax.set_title(f"EBM Marginalized Free Energy Distribution E(x) (Anomaly AUROC = {energy_auroc:.4f})", fontweight="bold", pad=10)
    ax.set_xlabel("Free Energy E(x)")
    ax.set_ylabel("Density")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)
    plt.tight_layout()
    save_figure(fig, "fig5_ebm_free_energy")

print(f"\nSaved all figures to '{OUT_DIR}/' and reusable values to '{SAVE_DIR}/'.")