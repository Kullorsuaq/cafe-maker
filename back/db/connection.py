import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "cafe_maker.db"

def get_conn():
  return sqlite3.connect(DB_PATH)