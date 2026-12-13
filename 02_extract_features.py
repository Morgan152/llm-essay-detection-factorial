from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from gensim.models import FastText
from sentence_transformers import SentenceTransformer

CORPUS_PATH = Path("data/corpus.parquet")
FEAT_DIR = Path("features")


def build_bpe_tfidf(texts: list[str]) -> sp.csr_matrix:
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(vocab_size=16000, special_tokens=["[UNK]"])
    tok.train_from_iterator(texts, trainer=trainer)
    bpe_docs = [" ".join(tok.encode(t).tokens) for t in texts]
    vec = TfidfVectorizer(tokenizer=str.split, lowercase=False, max_features=20000)
    return vec.fit_transform(bpe_docs)


def build_fasttext(texts: list[str]) -> np.ndarray:
    tokenized = [t.lower().split() for t in texts]
    ft = FastText(sentences=tokenized, vector_size=128, window=5, min_count=2, workers=8, epochs=5)
    vecs = np.zeros((len(tokenized), 256), dtype=np.float32)  # mean + max pool
    for i, words in enumerate(tokenized):
        if words:
            mat = np.array([ft.wv[w] for w in words], dtype=np.float32)
            vecs[i] = np.concatenate([mat.mean(axis=0), mat.max(axis=0)])
    return vecs


def build_transformer(texts: list[str]) -> np.ndarray:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(
        "BAAI/bge-m3",
        device=device,
        model_kwargs={"torch_dtype": torch.float16} if device == "cuda" else {},
    )
    emb = model.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)
    return np.asarray(emb, dtype=np.float32)


def main():
    FEAT_DIR.mkdir(exist_ok=True)
    df = pd.read_parquet(CORPUS_PATH)
    texts = df["text"].fillna("").tolist()

    # 1. Word TF-IDF
    p = FEAT_DIR / "word_tfidf.npz"
    if not p.exists():
        print("Extracting word_tfidf...")
        X = TfidfVectorizer(ngram_range=(1, 2), max_features=20000).fit_transform(texts)
        sp.save_npz(p, X)

    # 2. Char TF-IDF
    p = FEAT_DIR / "char_tfidf.npz"
    if not p.exists():
        print("Extracting char_tfidf...")
        X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=20000).fit_transform(texts)
        sp.save_npz(p, X)

    # 3. BPE TF-IDF
    p = FEAT_DIR / "bpe_tfidf.npz"
    if not p.exists():
        print("Extracting bpe_tfidf...")
        sp.save_npz(p, build_bpe_tfidf(texts))

    # 4. FastText (Static Dense)
    p = FEAT_DIR / "fasttext.npy"
    if not p.exists():
        print("Extracting fasttext...")
        np.save(p, build_fasttext(texts))

    # 5. BGE-M3 (Contextual Dense on GPU)
    p = FEAT_DIR / "transformer_bge_m3.npy"
    if not p.exists():
        print("Extracting transformer_bge_m3 on GPU...")
        np.save(p, build_transformer(texts))

    print("All 5 feature representations cached in features/.")


if __name__ == "__main__":
    main()