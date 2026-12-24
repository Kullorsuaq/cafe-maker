from services.model_loader import word2vec_recommend, xgb_model, word2vec_report

def recommend_ingredients(positive, mode="default", negative=None, topn=5, temperature=0.8):
  negative = negative or []

  if mode == "default":
    results = word2vec_recommend.wv.most_similar(positive=positive, negative=negative, topn=topn)
    return [{"ingredient": w, "score": round(float(s), 4)} for w, s in results]

def report_ingredients(positive, mode="default", negative=None, topn=5, temperature=0.8):
  negative = negative or []

  if mode == "default":
    results = word2vec_report.wv.most_similar(positive=positive, negative=negative, topn=topn)

    # raw = word2vec_report.predict_output_word(positive, topn=topn)
    # exclude = set(positive) | set(negative)
    # filtered = [(w, s) for w, s in raw if w not in exclude]

    return {
      "similar": [{"ingredient": w, "score": round(float(s), 4)} for w, s in results],
      # "predict": [{"ingredient": w, "score": round(float(s), 4)} for w, s in filtered[:topn]]
    }
  