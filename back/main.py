from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers.menu_router import router as menu_router

app = FastAPI(title="카페메이커 API")

app.add_middleware(
  CORSMiddleware,
  allow_origins=["http://localhost:5173"],
  allow_methods=["*"],
  allow_headers=["*"]
)

app.include_router(menu_router)

@app.get("/")
def home():
  return "안녕"