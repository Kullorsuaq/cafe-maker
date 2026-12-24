from fastapi import APIRouter
from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from services.recommendation import recommend_ingredients, report_ingredients

router = APIRouter()

class RecommendRequest(BaseModel):
  positive: List[str] = []
  negative: Optional[List[str]] = None #Optional[X]는 Union[X, None]의 줄임말, X 또는 None
  topn: int = 5
  temperature: float = 0.8

#재료 추천용
class IngredientRecommenRequest(RecommendRequest):
  mode: Literal["default", "similar", "substitute"] = "default"

class RecipeRecommendRequest(RecommendRequest):
  positive: List[str] = Field(..., min_length=1)

#페이지 처음 들어왔을 때, 
@router.post("/recommend/ingredients")
def recommend_ingredients_api(req: IngredientRecommenRequest):
  #레포트용
  return report_ingredients(positive=req.positive, mode=req.mode, topn=req.topn, temperature=req.temperature)