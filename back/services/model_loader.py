from pathlib import Path
from gensim.models import Word2Vec
import joblib

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"

word2vec_recommend = Word2Vec.load(str(MODELS_DIR / "word2vec_recommend.model"))
word2vec_report = Word2Vec.load(str(MODELS_DIR / "word2vec_report.model"))
xgb_model = joblib.load(MODELS_DIR / "xgb_compatibility.pkl")
kmeans_model = joblib.load(MODELS_DIR / "dong_kmeans.pkl")
kmeans_scaler = joblib.load(MODELS_DIR / "dong_scaler.pkl")
kmeans_feature_cols = joblib.load(MODELS_DIR / "dong_feature_cols.pkl")