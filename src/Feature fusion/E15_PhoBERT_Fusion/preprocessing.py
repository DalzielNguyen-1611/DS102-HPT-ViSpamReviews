"""Fold-wise leakage-safe preprocessing for metadata and TF-IDF+SVD."""

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

from config import SEED, SVD_DIM


def extract_raw_metadata(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack([
        df["rating"].values,
        np.log1p(df["num_sold"].clip(lower=0).values),
        np.log1p(df["num_review"].clip(lower=0).values),
    ]).astype(np.float32)


class FoldPreprocessor:
    """Fits metadata scaler and Word/Char TF-IDF + TruncatedSVD strictly on training data."""

    def __init__(self, use_meta: bool, use_tfidf: bool, svd_dim: int = SVD_DIM):
        self.use_meta = use_meta
        self.use_tfidf = use_tfidf
        self.svd_dim = svd_dim
        self.scaler = StandardScaler() if use_meta else None
        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000) if use_tfidf else None
        self.char_vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=5, max_features=30000) if use_tfidf else None
        self.svd = TruncatedSVD(n_components=svd_dim, random_state=SEED) if use_tfidf else None

    def fit_transform(self, texts_tr, meta_tr):
        out_meta = self.scaler.fit_transform(meta_tr).astype(np.float32) if self.use_meta else None
        out_tfidf = None
        if self.use_tfidf:
            Xw = self.word_vec.fit_transform(texts_tr)
            Xc = self.char_vec.fit_transform(texts_tr)
            X_sp = hstack([Xw, Xc]).tocsr()
            out_tfidf = self.svd.fit_transform(X_sp).astype(np.float32)
        return out_meta, out_tfidf

    def transform(self, texts_va, meta_va):
        out_meta = self.scaler.transform(meta_va).astype(np.float32) if self.use_meta else None
        out_tfidf = None
        if self.use_tfidf:
            Xw = self.word_vec.transform(texts_va)
            Xc = self.char_vec.transform(texts_va)
            X_sp = hstack([Xw, Xc]).tocsr()
            out_tfidf = self.svd.transform(X_sp).astype(np.float32)
        return out_meta, out_tfidf
