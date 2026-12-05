"""Student pipeline integrated into the Song Quadrant base application.

Final pipeline chosen in Section 12 and Section 14.2:
    Representation : learned embeddings (PANNs CNN14 2048d + SBERT 384d + ResNet-50 2048d = 4480d)
    Preprocessing  : SimpleImputer(strategy="median") -> StandardScaler()
    Transformation : LinearDiscriminantAnalysis(n_components=3)
    Balancing      : untreated (chosen in Section 13)
    Classifier     : KNeighborsClassifier(n_neighbors=17, metric="manhattan", weights="uniform")

Training reads only ``metadata.csv``, ``test_songs.csv`` and the media folders under
``dataset/dataset/`` (never ``av_values.csv``, ``truth/`` or ``merge_original/``).
"""

from __future__ import annotations

import hashlib
import itertools
import re
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from rapidfuzz.distance import JaroWinkler, Levenshtein
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

QUADRANTS = ("Q1", "Q2", "Q3", "Q4")
K = 17
METRIC = "manhattan"
WEIGHTS = "uniform"

AUDIO_DIM = 2048
LYRICS_DIM = 384
COVER_DIM = 2048

AUDIO_COLS = [f"panns_{i:04d}" for i in range(AUDIO_DIM)]
LYRICS_COLS = [f"sbert_{i:03d}" for i in range(LYRICS_DIM)]
COVER_COLS = [f"resnet_{i:04d}" for i in range(COVER_DIM)]
ALL_COLS = AUDIO_COLS + LYRICS_COLS + COVER_COLS

_HERE = Path(__file__).resolve().parent
_DATASET = _HERE.parent / "dataset"
_TABLES = _DATASET / "build" / "MERGE_ECAC" / "merge_ecac"
_MEDIA = _DATASET / "dataset"
METADATA_CSV = _TABLES / "metadata.csv"
TEST_CSV = _TABLES / "test_songs.csv"
AUDIO_DIR = _MEDIA / "audio"
LYRICS_DIR = _MEDIA / "lyrics"
COVERS_DIR = _MEDIA / "album_covers"
MODEL_PATH = _HERE / "model.joblib"
_CACHE_DIR = _HERE / "cache"

_VERSAO = r"(?:remix|edit|live|version|remaster\w*)"
_ETIQUETA = rf"(?i)[\(\[][^\)\]]*\b{_VERSAO}\b[^\)\]]*[\)\]]|\s-\s[^-]*\b{_VERSAO}\b.*$"
_EXPECTED_TREE = """\
app_project/
  base_app/
  dataset/
    build/MERGE_ECAC/merge_ecac/metadata.csv
    build/MERGE_ECAC/merge_ecac/test_songs.csv
    dataset/audio/
    dataset/lyrics/
    dataset/album_covers/
"""

_EMBEDDERS: dict = {}
_MODEL_CACHE: dict = {"path": None, "mtime_ns": None, "bundle": None}


def _ensure_extractors_on_path() -> None:
    """Allow importing ecac_extractors from base_app/ or sibling ECAC_pretrained_extractors/."""
    for candidate in (_HERE, _HERE.parent / "ECAC_pretrained_extractors"):
        if (candidate / "ecac_extractors").is_dir() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))


def _get_embedder(domain: str):
    if domain not in _EMBEDDERS:
        _ensure_extractors_on_path()
        if domain == "audio":
            from ecac_extractors.audio import AudioEmbedder as ModelCls
        elif domain == "lyrics":
            from ecac_extractors.lyrics import LyricsEmbedder as ModelCls
        elif domain == "cover":
            from ecac_extractors.covers import CoverEmbedder as ModelCls
        else:
            raise ValueError(f"Unknown domain: {domain}")
        _EMBEDDERS[domain] = ModelCls()
    return _EMBEDDERS[domain]


def _require_dataset(metadata_csv: Path, test_csv: Path) -> None:
    """Stop with the expected tree when a folder the app needs was moved."""
    required = [metadata_csv, test_csv, AUDIO_DIR, LYRICS_DIR, COVERS_DIR]
    missing = [path for path in required if not path.exists()]
    if not missing:
        return
    lines = "\n".join(f"  {path}" for path in missing)
    raise FileNotFoundError(
        "The dataset is not where this app expects it.\n"
        f"Missing:\n{lines}\n"
        "Keep this layout, with dataset next to base_app:\n"
        f"{_EXPECTED_TREE}"
    )


def _find_media(folder: Path, song_id, suffix: str) -> Path | None:
    """File for this song id under Q1, Q2, Q3 or Q4, or None when there is none."""
    song_id = "" if song_id is None else str(song_id).strip()
    if song_id == "":
        return None
    for quadrant in QUADRANTS:
        path = folder / quadrant / f"{song_id}{suffix}"
        if path.is_file():
            return path
    return None


def _norm_text(value) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", str(value).lower())).strip()


def _clean_training_songs(songs_all: pd.DataFrame, held_out: set[str]) -> pd.DataFrame:
    """Apply the exact Section 4.1.6 deduplication and test-boundary cleaning without reading av_values/truth."""
    df_all = songs_all.drop_duplicates().copy()
    df_all["particao"] = np.where(df_all["Audio_Song"].isin(held_out), "teste", "treino")

    def _file_md5(song_id: str) -> str | None:
        p = _find_media(AUDIO_DIR, song_id, ".mp3")
        return hashlib.md5(p.read_bytes()).hexdigest() if p is not None else None

    df_all["audio_md5"] = df_all["Audio_Song"].map(_file_md5)
    titulo = df_all["Title"].str.replace(_ETIQUETA, "", regex=True)
    df_all["art_tit"] = df_all["Artist"].map(_norm_text) + " | " + titulo.map(_norm_text)

    e_audio = {
        pair
        for _, grp in df_all.groupby("audio_md5")
        for pair in itertools.combinations(grp.index, 2)
    }

    vals, idxs = df_all["art_tit"].tolist(), df_all.index
    nums = [re.findall(r"\d+", s) for s in vals]
    e_at = {
        (idxs[i], idxs[j])
        for i, j in itertools.combinations(range(len(vals)), 2)
        if nums[i] == nums[j]
        and JaroWinkler.similarity(vals[i], vals[j]) >= 0.95
        and Levenshtein.normalized_similarity(vals[i], vals[j]) >= 0.90
    }

    grav_fronteira = [(a, b) for a, b in e_audio if df_all.at[a, "particao"] != df_all.at[b, "particao"]]
    mus_fronteira = [(a, b) for a, b in e_at if df_all.at[a, "particao"] != df_all.at[b, "particao"]]

    same_side = lambda a, b: df_all.at[a, "particao"] == df_all.at[b, "particao"]
    rem = {max(a, b) for a, b in e_audio if same_side(a, b)}
    rem |= {
        a if df_all.at[a, "particao"] == "treino" else b
        for a, b in grav_fronteira + mus_fronteira
    }

    df_train = songs_all.loc[~songs_all["Audio_Song"].isin(held_out)].drop_duplicates().copy()
    df_train = df_train.loc[~df_train.index.isin(rem)].copy()
    df_train = df_train.loc[df_train["Quadrant"].str.strip() != ""].reset_index(drop=True)
    return df_train


# === STUDENT: metadata features ===
def metadata_features(metadata: dict | None) -> dict:
    """The final model (Section 12 & 14.2) uses learned media embeddings only (no metadata columns)."""
    del metadata
    return {}


def cached_vector(path, compute, cache_name: str) -> np.ndarray:
    """Vector for this file. Computed once per ``cache_name`` and file contents."""
    path = Path(path)
    digest = hashlib.sha256()
    digest.update(cache_name.encode("utf-8"))
    digest.update(b"\0")
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    folder = _CACHE_DIR / _cache_folder(cache_name)
    folder.mkdir(parents=True, exist_ok=True)
    stored = folder / f"{digest.hexdigest()}.npy"
    if stored.is_file():
        return np.load(stored)
    vector = np.asarray(compute(path), dtype=np.float32).reshape(-1)
    np.save(stored, vector)
    return vector


def _cache_folder(cache_name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in cache_name.strip())
    return cleaned or "embedding"


def _embed_or_nan(path, domain: str, dim: int, cache_name: str) -> np.ndarray:
    """Return a float64 vector of length ``dim``, or all-NaN if file is absent/unreadable."""
    if path is None:
        return np.full(dim, np.nan, dtype=np.float64)
    p = Path(path)
    if not p.is_file():
        return np.full(dim, np.nan, dtype=np.float64)
    try:
        vec = cached_vector(p, lambda fp: _get_embedder(domain)(fp), cache_name)
        vec = np.asarray(vec, dtype=np.float32).astype(np.float64).reshape(-1)
        if vec.shape[0] != dim or not np.isfinite(vec).all():
            return np.full(dim, np.nan, dtype=np.float64)
        return vec
    except Exception:
        return np.full(dim, np.nan, dtype=np.float64)


# === STUDENT: audio features (PANNs CNN14, 2048d) ===
def audio_features(audio_path=None) -> dict:
    """Extract 2048-d PANNs CNN14 audio embedding, or NaNs when absent/unreadable."""
    vec = _embed_or_nan(audio_path, "audio", AUDIO_DIM, "panns_cnn14_32khz")
    return dict(zip(AUDIO_COLS, vec.tolist()))


# === STUDENT: lyric features (SBERT all-MiniLM-L6-v2, 384d) ===
def lyric_features(lyrics_path=None) -> dict:
    """Extract 384-d SBERT lyrics embedding, or NaNs when absent/unreadable."""
    vec = _embed_or_nan(lyrics_path, "lyrics", LYRICS_DIM, "sbert_all_minilm_l6_v2")
    return dict(zip(LYRICS_COLS, vec.tolist()))


# === STUDENT: cover features (ResNet-50, 2048d) ===
def cover_features(cover_path=None) -> dict:
    """Extract 2048-d ResNet-50 cover embedding, or NaNs when absent/unreadable."""
    vec = _embed_or_nan(cover_path, "cover", COVER_DIM, "resnet50_imagenet")
    return dict(zip(COVER_COLS, vec.tolist()))


def feature_row(metadata, audio_path=None, lyrics_path=None, cover_path=None) -> dict:
    """One song, in the exact order [audio (2048) | lyrics (384) | cover (2048)] = 4480 columns."""
    parts = [
        metadata_features(metadata),
        audio_features(audio_path),
        lyric_features(lyrics_path),
        cover_features(cover_path),
    ]
    row = {}
    for part in parts:
        if not isinstance(part, dict):
            raise TypeError("Each feature function must return a dict of named values.")
        overlap = set(row) & set(part)
        if overlap:
            names = ", ".join(sorted(overlap))
            raise ValueError(f"Feature name used twice: {names}. Use each name in one function.")
        row.update(part)
    return row


# === STUDENT: final pipeline (learned | LDA d=3 | kNN k=17, manhattan, uniform) ===
def make_pipeline() -> Pipeline:
    """Final pipeline selected in Sections 12–14: median imputation, scaling, LDA(3), kNN(17)."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("lda", LinearDiscriminantAnalysis(n_components=3)),
            ("knn", KNeighborsClassifier(n_neighbors=K, metric=METRIC, weights=WEIGHTS)),
        ]
    )


def _load_optional_npz_cache() -> tuple[dict, dict, dict]:
    """Optional speedup during train(): reuse sibling cache_sec13_embeddings.npz if present."""
    p_map, s_map, r_map = {}, {}, {}
    npz_path = _HERE.parent / "cache_sec13_embeddings.npz"
    if npz_path.is_file():
        z = np.load(npz_path, allow_pickle=True)
        for k_id, v in zip(z["panns_ids"], z["panns_mat"]):
            p_map[str(k_id)] = np.asarray(v, dtype=np.float32).astype(np.float64)
        for k_id, v in zip(z["sbert_ids"], z["sbert_mat"]):
            s_map[str(k_id)] = np.asarray(v, dtype=np.float32).astype(np.float64)
        for k_id, v in zip(z["resnet_ids"], z["resnet_mat"]):
            r_map[str(k_id)] = np.asarray(v, dtype=np.float32).astype(np.float64)
    return p_map, s_map, r_map


def train(metadata_csv=None, test_csv=None, model_path=None) -> Path:
    """Fit the final pipeline on the 908 cleaned training songs and write ``model.joblib``."""
    warnings.filterwarnings("ignore", message="Variables are collinear")
    metadata_csv = Path(metadata_csv or METADATA_CSV)
    test_csv = Path(test_csv or TEST_CSV)
    model_path = Path(model_path or MODEL_PATH)
    _require_dataset(metadata_csv, test_csv)

    songs_all = pd.read_csv(metadata_csv, dtype=str, keep_default_na=False, encoding="utf-8")
    held_out = set(pd.read_csv(test_csv, dtype=str, keep_default_na=False)["Audio_Song"])
    songs = _clean_training_songs(songs_all, held_out)
    if songs.empty:
        raise ValueError("No training songs left after holding out the test partition.")

    p_cache, s_cache, r_cache = _load_optional_npz_cache()
    matrix_rows = []
    for rec in songs.to_dict(orient="records"):
        aid = str(rec.get("Audio_Song", "")).strip()
        lid = str(rec.get("Lyric_Song", "")).strip()
        v_a = p_cache.get(aid)
        if v_a is None:
            v_a = _embed_or_nan(_find_media(AUDIO_DIR, aid, ".mp3"), "audio", AUDIO_DIM, "panns_cnn14_32khz")
        v_l = s_cache.get(aid)
        if v_l is None:
            v_l = _embed_or_nan(_find_media(LYRICS_DIR, lid, ".txt"), "lyrics", LYRICS_DIM, "sbert_all_minilm_l6_v2")
        v_c = r_cache.get(aid)
        if v_c is None:
            v_c = _embed_or_nan(_find_media(COVERS_DIR, aid, ".jpg"), "cover", COVER_DIM, "resnet50_imagenet")
        row_vec = np.concatenate([v_a, v_l, v_c]).astype(np.float64)
        row_vec[~np.isfinite(row_vec)] = np.nan
        matrix_rows.append(row_vec)

    X_train = np.vstack(matrix_rows)
    y_train = songs["Quadrant"].to_numpy()

    pipeline = make_pipeline()
    pipeline.fit(X_train, y_train)

    joblib.dump(
        {
            "pipeline": pipeline,
            "columns": ALL_COLS,
            "sklearn": sklearn.__version__,
            "n_train": int(len(y_train)),
            "hyperparameters": {"k": K, "metric": METRIC, "weights": WEIGHTS},
        },
        model_path,
    )
    return model_path


def _load_bundle(model_path: Path) -> dict:
    mtime_ns = model_path.stat().st_mtime_ns
    if (
        _MODEL_CACHE["bundle"] is not None
        and _MODEL_CACHE["path"] == model_path
        and _MODEL_CACHE["mtime_ns"] == mtime_ns
    ):
        return _MODEL_CACHE["bundle"]
    bundle = joblib.load(model_path)
    _MODEL_CACHE["path"] = model_path
    _MODEL_CACHE["mtime_ns"] = mtime_ns
    _MODEL_CACHE["bundle"] = bundle
    return bundle


def predict(metadata, audio_path=None, lyrics_path=None, cover_path=None, model_path=None) -> dict:
    """Load the stored pipeline and score one song. Never fits."""
    model_path = Path(model_path or MODEL_PATH)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"No stored model at {model_path}. Run `python student_pipeline.py` first."
        )
    bundle = _load_bundle(model_path)
    pipeline = bundle["pipeline"]
    columns = list(bundle["columns"])

    row = feature_row(metadata, audio_path, lyrics_path, cover_path)
    _require_stored_columns(row, columns)

    vec = np.array([row[name] for name in columns], dtype=np.float64).reshape(1, -1)
    vec[~np.isfinite(vec)] = np.nan

    missing_inputs = []
    if np.isnan(vec[0, :AUDIO_DIM]).all():
        missing_inputs.append("audio")
    if np.isnan(vec[0, AUDIO_DIM : AUDIO_DIM + LYRICS_DIM]).all():
        missing_inputs.append("lyrics")
    if np.isnan(vec[0, AUDIO_DIM + LYRICS_DIM :]).all():
        missing_inputs.append("cover")

    if len(missing_inputs) == 3:
        raise ValueError(
            "Nenhum ficheiro válido fornecido (áudio, letra ou capa). "
            "Como o modelo final não usa colunas de metadados, é necessário carregar pelo menos um ficheiro."
        )

    quadrant = str(pipeline.predict(vec)[0])
    proba_vec = pipeline.predict_proba(vec)[0]
    probabilities = {name: 0.0 for name in QUADRANTS}
    for name, probability in zip(pipeline.classes_, proba_vec):
        label = str(name)
        if label in probabilities:
            probabilities[label] = float(probability)

    return {
        "quadrant": quadrant,
        "confidence": float(max(probabilities.values())),
        "probabilities": probabilities,
        "missing_inputs": missing_inputs,
    }


def _require_stored_columns(row: dict, columns: list[str]) -> None:
    if set(row) == set(columns):
        return
    raise ValueError(
        "Feature columns changed since the model was stored. "
        "Run `python student_pipeline.py` again so model.joblib matches the feature functions. "
        f"(Stored: {len(columns)} cols, Current: {len(row)} cols)"
    )


if __name__ == "__main__":
    import student_pipeline

    path = student_pipeline.train()
    print(f"wrote {path}")
