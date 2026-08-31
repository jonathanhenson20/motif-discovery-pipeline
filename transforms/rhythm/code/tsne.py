import numpy as np
import json
from pathlib import Path
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

def process(fname):
    print(fname)
    key = "step1"
    with open(f"../Annotated/{fname}/{fname}_ann.tsv") as fin:
        info = fin.readlines()
    pattern_list = [x.strip().split() for x in info]

    emb = np.load(f"../Annotated/{fname}/{fname}_{key}.npy")

    embs = []
    labels = []
    for label, mids in pattern_list:
        mids = mids.split(",")
        mids = [int(x) for x in mids]
        p_emb = (emb[mids]).mean(axis=0)
        embs.append(p_emb)
        labels.append(int(label))

    embs = np.array(embs)
    labels = np.array(labels)
    classes = np.unique(labels)

    perplexity = min(30, len(embs) // 3)
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
    X_2d = tsne.fit_transform(embs)

    plt.figure(figsize=(8, 6))

    for cls in classes:
        plt.scatter(X_2d[labels == cls, 0], X_2d[labels == cls, 1], label=f"Class {cls}", s=30)

    plt.title("t-SNE Projection with Binary Labels")
    plt.xlabel("t-SNE Component 1")
    plt.ylabel("t-SNE Component 2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"tsne/{fname}.png")
        

if __name__ == "__main__":
    with open("../full.json") as fin:
        flist = json.load(fin)

    for f in flist:
        fname = Path(f).stem
        process(fname)

    
