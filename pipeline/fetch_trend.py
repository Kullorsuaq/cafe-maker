import sys, os, requests
from dotenv import load_dotenv
from collections import Counter
import pandas as pd
from back.db.connection import get_conn
from back.db.schema import init_db
from back.db.writer import insert_or_ignore, insert_or_replace

load_dotenv()
COMMERCIAL_API_KEY = os.getenv("COMMERCIAL_API_KEY")
DONG_API_KEY = os.getenv("DONG_API_KEY")