import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from cnn_work import load_images

images, labels, *_ = load_images()
data_bw = images @ np.array([.299, .587, .114])
X = data_bw.reshape(len(images), -1)

# ---- Feature engineering: average-pooling and center-crop ----
def avg_pool(X, k):
    N, H, W = X.shape
    h, w2 = H // k, W // k
    return X.reshape(N, h, k, w2, k).mean(axis=(2, 4)).reshape(N, -1)

feat_sets = {
    "grayscale 80x80": X,
    "avgpool 2x2":     avg_pool(data_bw, 2),
    "avgpool 4x4":     avg_pool(data_bw, 4),
    "center 40x40":    data_bw[:, 20:60, 20:60].reshape(len(data_bw), -1),
}

print(f"{'features':>18} {'n_feat':>7} {'in':>8} {'out':>8}")
for name, Xf in feat_sets.items():
    Xtr, Xte, ytr, yte = train_test_split(Xf, labels, test_size=0.10, random_state=42)
    p = Pipeline([("sc", StandardScaler()),
                  ("clf", LogisticRegression(solver="liblinear"))])
    p.fit(Xtr, ytr)
    ins = accuracy_score(ytr, p.predict(Xtr))
    out = accuracy_score(yte, p.predict(Xte))
    print(f"{name:>18} {Xf.shape[1]:>7} {ins:>8.4f} {out:>8.4f}")
