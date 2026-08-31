import numpy as np
from pathlib import Path
import json
import sys
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report
import warnings
warnings.filterwarnings("ignore")


def kfold_linear_test(X, y):
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scores = []
    for train_idx, test_idx in kf.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # clf = MLPClassifier(solver='lbfgs', hidden_layer_sizes=(512, 128, 32))
        clf = LinearSVC(C=1.0, dual="auto", max_iter=10000)
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        score = classification_report(y_test, y_pred, output_dict=True)
        scores.append(score["accuracy"])
        
    return np.mean(scores)


BASE = Path(__file__).resolve().parent.parent


def main():
    import argparse
    ap = argparse.ArgumentParser(
        description="Linear-probe (5-fold LinearSVC) pattern-classification eval "
                    "over the Annotated set. Reads per-event embeddings from "
                    "Annotated/<piece>/<piece>_<key>.npz and pools them by the "
                    "annotated pattern spans in <piece>_ann.tsv.")
    ap.add_argument("--key", default="patterngraph",
                    help="embedding suffix: Annotated/<piece>/<piece>_<key>.npz")
    ap.add_argument("--annotated-dir", type=Path, default=BASE / "Annotated")
    ap.add_argument("--full-json", type=Path, default=BASE / "full.json")
    ap.add_argument("--out", type=Path, default=None,
                    help="output CSV (default: <BASE>/<key>.csv)")
    args = ap.parse_args()

    # full.json holds absolute paths from the source cluster; resolve each piece
    # to the LOCAL Annotated dir by stem so this runs anywhere.
    valid_stems = [Path(p).stem for p in json.loads(args.full_json.read_text())]
    out_path = args.out or (BASE / f"{args.key}.csv")

    accs = []
    with open(out_path, "w") as f_out:
        for stem in valid_stems:
            pdir = args.annotated_dir / stem
            emb_path = pdir / f"{stem}_{args.key}.npz"
            ann_path = pdir / f"{stem}_ann.tsv"
            if not emb_path.exists() or not ann_path.exists():
                print(f"skip {stem}: missing {'emb' if not emb_path.exists() else 'ann'}")
                continue
            emb = np.load(emb_path)["event_emb"]

            pattern_list = [x.strip().split() for x in ann_path.read_text().splitlines() if x.strip()]
            embs, labels = [], []
            for label, mids in pattern_list:
                mids = [int(x) for x in mids.split(",")]
                embs.append(emb[mids].mean(axis=0))
                labels.append(int(label))
            embs = np.array(embs)
            labels = np.array(labels)

            if len(np.unique(labels)) < 2:
                continue
            try:
                acc = kfold_linear_test(embs, labels)
                print(f"{stem:30s} acc={acc:.4f}  (n_patterns={len(labels)})")
                f_out.write(f"{stem},{acc}\n")
                accs.append(acc)
            except Exception as e:
                print(f"{stem:30s} Failed: {e}")

    if accs:
        print(f"\n[{args.key}] mean acc over {len(accs)} pieces = {np.mean(accs):.4f}")
        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
