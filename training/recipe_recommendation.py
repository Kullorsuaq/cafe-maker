#word2vec로 재료별 벡터 만들고 유사한 재료 뽑기
import numpy as np
from gensim.models import Word2Vec
from itertools import combinations
import random
import pandas as pd
from sklearn.model_selection import train_test_split, KFold
from collections import Counter
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix, classification_report, average_precision_score
import joblib
from pathlib import Path
import shap

MODEL_SAVE = False

recipes = [ 
    # =========================
    # 커피 메뉴
    # =========================

    ["에스프레소", "물"],
    ["에스프레소", "물"],
    ["에스프레소", "우유"],
    ["에스프레소", "우유"],
    ["에스프레소", "우유", "바닐라시럽"],
    ["에스프레소", "우유", "카라멜시럽"],
    ["에스프레소", "우유", "헤이즐넛시럽"],
    ["에스프레소", "우유", "초코소스"],
    ["에스프레소", "우유", "초콜릿"],
    ["에스프레소", "우유", "흑당시럽"],
    ["에스프레소", "우유", "시나몬"],
    ["에스프레소", "우유", "휘핑크림"],
    ["에스프레소", "우유", "초코소스", "휘핑크림"],
    ["에스프레소", "우유", "카라멜시럽", "휘핑크림"],
    ["에스프레소", "우유", "바닐라시럽"],
    ["에스프레소", "우유", "흑당시럽"],
    ["에스프레소", "아이스크림"],
    ["에스프레소", "아이스크림", "초콜릿"],

    # =========================
    # 콜드브루 메뉴
    # =========================

    ["콜드브루", "물"],
    ["콜드브루", "물"],
    ["콜드브루", "우유"],
    ["콜드브루", "우유"],
    ["콜드브루", "우유", "바닐라시럽"],
    ["콜드브루", "우유", "흑당시럽"],
    ["콜드브루", "우유", "카라멜시럽"],
    ["콜드브루", "토닉워터"],
    ["콜드브루", "토닉워터"],
    ["콜드브루", "토닉워터", "레몬"],
    ["콜드브루", "오렌지"],

    # =========================
    # 말차 / 티 / 곡물 라떼
    # =========================

    ["말차", "우유"],
    ["말차", "우유"],
    ["말차", "우유", "바닐라시럽"],
    ["말차", "우유", "휘핑크림"],
    ["말차", "우유", "아이스크림"],
    ["말차", "에스프레소", "우유"],
    ["말차", "초콜릿", "우유"],
    ["얼그레이", "우유"],
    ["얼그레이", "우유", "바닐라시럽"],
    ["얼그레이", "우유", "휘핑크림"],
    ["홍차", "우유"],
    ["홍차", "우유", "바닐라시럽"],
    ["홍차", "복숭아"],
    ["홍차", "레몬", "꿀"],
    ["캐모마일", "꿀", "물"],
    ["캐모마일", "복숭아", "꿀"],
    ["캐모마일", "레몬", "꿀"],
    ["흑임자", "우유"],
    ["흑임자", "우유", "꿀"],
    ["흑임자", "우유", "곡물파우더"],
    ["쑥", "우유"],
    ["쑥", "우유", "꿀"],
    ["쑥", "우유", "팥"],
    ["밤", "우유"],
    ["밤", "우유", "꿀"],
    ["고구마", "우유"],
    ["고구마", "우유", "꿀"],
    ["곡물파우더", "우유"],
    ["곡물파우더", "우유", "꿀"],

    # =========================
    # 과일 라떼 / 요거트
    # =========================

    ["딸기", "우유"],
    ["딸기", "우유"],
    ["딸기", "우유", "연유"],
    ["딸기", "우유", "휘핑크림"],
    ["딸기", "우유", "아이스크림"],
    ["바나나", "우유"],
    ["바나나", "우유", "꿀"],
    ["바나나", "우유", "초콜릿"],
    ["망고", "우유"],
    ["망고", "우유", "요거트"],
    ["망고", "요거트", "꿀"],
    ["복숭아", "우유"],
    ["복숭아", "요거트", "꿀"],
    ["블루베리", "우유"],
    ["블루베리", "요거트", "꿀"],
    ["블루베리", "우유", "아이스크림"],
    ["청포도", "요거트"],
    ["청포도", "요거트", "꿀"],
    ["딸기", "요거트", "꿀"],
    ["바나나", "요거트", "꿀"],

    # =========================
    # 에이드 / 과일 음료
    # =========================

    ["레몬", "탄산수"],
    ["레몬", "탄산수"],
    ["레몬", "탄산수", "꿀"],
    ["레몬", "탄산수", "민트"],
    ["레몬", "탄산수", "바질"],
    ["자몽", "탄산수"],
    ["자몽", "탄산수", "꿀"],
    ["자몽", "탄산수"],
    ["유자", "탄산수"],
    ["유자", "탄산수", "꿀"],
    ["유자", "레몬", "탄산수"],
    ["유자", "물", "꿀"],
    ["딸기", "탄산수"],
    ["딸기", "탄산수", "레몬"],
    ["딸기", "레몬", "민트", "탄산수"],
    ["청포도", "탄산수"],
    ["청포도", "탄산수", "레몬"],
    ["망고", "탄산수"],
    ["망고", "패션후르츠", "탄산수"],
    ["패션후르츠", "탄산수"],
    ["패션후르츠", "레몬", "탄산수"],
    ["복숭아", "탄산수"],
    ["복숭아", "레몬", "탄산수"],
    ["오렌지", "탄산수"],
    ["오렌지", "레몬", "탄산수"],
    ["바질", "레몬", "탄산수"],
    ["생강", "레몬", "꿀", "물"],

    # =========================
    # 티 / 과일 티
    # =========================

    ["유자", "홍차", "꿀"],
    ["유자", "녹차", "꿀"],
    ["자몽", "홍차", "꿀"],
    ["레몬", "홍차", "꿀"],
    ["복숭아", "홍차", "꿀"],
    ["복숭아", "얼그레이", "꿀"],
    ["청포도", "홍차"],
    ["오렌지", "홍차"],
    ["생강", "꿀", "물"],
    ["레몬", "생강", "꿀", "물"],
    ["유자", "생강", "꿀", "물"],

    # =========================
    # 디저트 / 특색 메뉴
    # =========================

    ["초콜릿", "우유"],
    ["초콜릿", "우유", "휘핑크림"],
    ["초코소스", "우유", "휘핑크림"],
    ["초콜릿", "우유", "마시멜로"],
    ["초코소스", "우유", "아이스크림"],
    ["딸기", "우유", "연유", "휘핑크림"],
    ["바나나", "우유", "초콜릿", "휘핑크림"],
    ["코코넛", "우유", "코코넛밀크"],
    ["코코넛밀크", "망고"],
    ["코코넛밀크", "망고"],
    ["타피오카펄", "우유", "흑당시럽"],
    ["타피오카펄", "우유", "흑당시럽"],
    ["크림치즈", "우유", "휘핑크림"],
    ["크림치즈", "우유", "딸기"],
    ["크림치즈", "우유", "블루베리"],

    # =========================
    # 인기 메뉴 중복 수집
    # =========================

    ["에스프레소", "물"],
    ["에스프레소", "우유"],
    ["에스프레소", "우유", "바닐라시럽"],
    ["에스프레소", "우유", "카라멜시럽"],
    ["콜드브루", "물"],
    ["콜드브루", "우유"],
    ["말차", "우유"],
    ["딸기", "우유"],
    ["딸기", "우유", "연유"],
    ["망고", "요거트", "꿀"],
    ["레몬", "탄산수"],
    ["자몽", "탄산수", "꿀"],
    ["유자", "탄산수", "꿀"],
    ["복숭아", "홍차", "꿀"],
    ["흑임자", "우유"],
    ["고구마", "우유"],
    ["에스프레소", "오트밀크"],
    ["에스프레소", "오트밀크"],
    ["콜드브루", "오트밀크"],
    ["말차", "오트밀크"],
    ["말차", "아몬드밀크"],
    ["홍차", "아몬드밀크", "꿀"],
    ["라임", "탄산수"],
    ["라임", "탄산수", "민트"],
    ["라임", "탄산수", "꿀"],
    ["사과", "탄산수"],
    ["사과", "탄산수", "레몬"],
    ["사과", "시나몬", "탄산수"],
    ["에스프레소", "메이플시럽", "우유"],
    ["콜드브루", "메이플시럽", "우유"],
    ["라벤더", "꿀", "물"],
    ["라벤더", "레몬", "꿀"],
    ["라벤더", "우유", "꿀"],
    ["로즈마리", "자몽", "탄산수"],
    ["로즈마리", "레몬", "꿀", "물"],
    ["아사이", "요거트", "꿀"],
    ["아사이", "바나나", "요거트"],
    ["아사이", "청포도", "탄산수"],
    ["치아시드", "요거트", "꿀"],
    ["치아시드", "망고", "요거트"],
    ["치아시드", "코코넛밀크", "망고"],

    # =========================
    # 추가 수집3(희귀 재료 집중 강화)
    # =========================

    ["바질", "오렌지", "탄산수"],
    ["바질", "코코넛밀크", "탄산수"],
    ["바질", "유자", "꿀"],
    ["콜드브루", "메이플시럽"],
    ["콜드브루", "시나몬", "우유"],
    ["콜드브루", "코코넛", "우유"],
    ["흑임자", "바나나", "요거트"],
    ["흑임자", "메이플시럽", "우유"],
    ["흑임자", "아몬드밀크"],
    ["흑임자", "쑥", "요거트"],
    ["얼그레이", "메이플시럽", "우유"],
    ["얼그레이", "사과", "꿀"],
    ["얼그레이", "코코넛밀크"],
    ["밤", "코코넛밀크"],
    ["밤", "아몬드밀크", "꿀"],
    ["밤", "시나몬", "우유"],
    ["쑥", "크림치즈", "우유"],
    ["쑥", "밤", "우유"],
    ["쑥", "연유", "우유"],
    ["팥", "쑥", "우유"],
    ["팥", "크림치즈"],
    ["팥", "코코넛밀크"],
    ["코코넛", "아몬드밀크"],
    ["코코넛", "패션후르츠"],
    ["코코넛", "라임", "탄산수"],
    ["마시멜로", "크림치즈", "우유"],
    ["마시멜로", "코코넛", "우유"],
    ["마시멜로", "흑당시럽", "우유"],
    ["녹차", "코코넛밀크"],
    ["녹차", "흑임자", "우유"],
    ["녹차", "사과", "꿀"],
    ["에스프레소", "오트밀크", "시나몬"],
    ["말차", "오트밀크", "꿀"],
    ["아몬드밀크", "흑임자"],
    ["아몬드밀크", "꿀", "물"],
    ["얼그레이", "아몬드밀크", "꿀"],
    ["라임", "코코넛밀크"],
    ["라임", "패션후르츠", "탄산수"],
    ["라임", "생강", "탄산수"],
    ["사과", "홍차", "꿀"],
    ["사과", "민트", "탄산수"],
    ["메이플시럽", "아몬드밀크", "우유"],
    ["메이플시럽", "고구마", "우유"],
    ["메이플시럽", "흑임자", "우유"],
    ["라벤더", "사과", "꿀"],
    ["라벤더", "자몽", "탄산수"],
    ["라벤더", "캐모마일", "꿀"],
    ["로즈마리", "사과", "탄산수"],
    ["로즈마리", "청포도", "탄산수"],
    ["아사이", "코코넛", "요거트"],
    ["아사이", "치아시드", "코코넛밀크"],
    ["아사이", "패션후르츠", "탄산수"],
    ["치아시드", "사과", "요거트"],
    ["치아시드", "꿀", "요거트"],
]

ingredient_tags = {
       "오트밀크": {
        "sweet": 0, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 1,
        "fruit": 0, "dairy": 0, "creamy": 1,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 1, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "아몬드밀크": {
        "sweet": 0, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 1,
        "fruit": 0, "dairy": 0, "creamy": 1,
        "sparkling": 0, "herbal": 0, "nutty": 1,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "라임": {
        "sweet": 0, "sour": 1, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 1, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "사과": {
        "sweet": 1, "sour": 1, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 1, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "메이플시럽": {
        "sweet": 1, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 1,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 1, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "라벤더": {
        "sweet": 0, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 1, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "로즈마리": {
        "sweet": 0, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 1, "nutty": 0,
        "earthy": 1, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "아사이": {
        "sweet": 0, "sour": 1, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 1, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "치아시드": {
        "sweet": 0, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 1,
        "earthy": 1, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 1
    },
    "망고": {
        "sweet": 1, "sour": 1, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 1, "dairy": 0, "creamy": 1,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "딸기": {
        "sweet": 1, "sour": 1, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 1, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "우유": {
        "sweet": 0, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 1,
        "fruit": 0, "dairy": 1, "creamy": 1,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "연유": {
        "sweet": 1, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 1,
        "fruit": 0, "dairy": 1, "creamy": 1,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "휘핑크림": {
        "sweet": 1, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 0, "dairy": 1, "creamy": 1,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 1
    },
    "요거트": {
        "sweet": 0, "sour": 1, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 1,
        "fruit": 0, "dairy": 1, "creamy": 1,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "꿀": {
        "sweet": 1, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 1,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "탄산수": {
        "sweet": 0, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 1,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 1, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "레몬": {
        "sweet": 0, "sour": 1, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 1, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "민트": {
        "sweet": 0, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 1, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "바질": {
        "sweet": 0, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 1, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "유자": {
        "sweet": 1, "sour": 1, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 1, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "생강": {
        "sweet": 0, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 1, "liquid": 0,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 1, "nutty": 0,
        "earthy": 1, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "에스프레소": {
        "sweet": 0, "sour": 0, "bitter": 1,
        "savory": 0, "spicy": 0, "liquid": 1,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 1, "tea": 0,
        "coffee": 1, "topping": 0
    },
    "물": {
        "sweet": 0, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 1,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "바닐라시럽": {
        "sweet": 1, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 1,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "카라멜시럽": {
        "sweet": 1, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 1,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 1, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "헤이즐넛시럽": {
        "sweet": 1, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 1,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 1,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "흑당시럽": {
        "sweet": 1, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 1,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 1, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "초코소스": {
        "sweet": 1, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 1,
        "fruit": 0, "dairy": 0, "creamy": 1,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 1, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "초콜릿": {
        "sweet": 1, "sour": 0, "bitter": 1,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 1, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "시나몬": {
        "sweet": 0, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 1, "liquid": 0,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 1, "nutty": 0,
        "earthy": 1, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "아이스크림": {
        "sweet": 1, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 0, "dairy": 1, "creamy": 1,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 1
    },
    "토닉워터": {
        "sweet": 1, "sour": 0, "bitter": 1,
        "savory": 0, "spicy": 0, "liquid": 1,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 1, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "콜드브루": {
        "sweet": 0, "sour": 0, "bitter": 1,
        "savory": 0, "spicy": 0, "liquid": 1,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 1, "tea": 0,
        "coffee": 1, "topping": 0
    },
    "오렌지": {
        "sweet": 1, "sour": 1, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 1, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "자몽": {
        "sweet": 0, "sour": 1, "bitter": 1,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 1, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "코코넛밀크": {
        "sweet": 1, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 1,
        "fruit": 0, "dairy": 0, "creamy": 1,
        "sparkling": 0, "herbal": 0, "nutty": 1,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "타피오카펄": {
        "sweet": 0, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 1
    },
    "얼그레이": {
        "sweet": 0, "sour": 0, "bitter": 1,
        "savory": 0, "spicy": 0, "liquid": 1,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 1, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 1,
        "coffee": 0, "topping": 0
    },
    "홍차": {
        "sweet": 0, "sour": 0, "bitter": 1,
        "savory": 0, "spicy": 0, "liquid": 1,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 1, "tea": 1,
        "coffee": 0, "topping": 0
    },
    "말차": {
        "sweet": 0, "sour": 0, "bitter": 1,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 1, "nutty": 0,
        "earthy": 1, "roasted": 0, "tea": 1,
        "coffee": 0, "topping": 0
    },
    "캐모마일": {
        "sweet": 0, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 1,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 1, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 1,
        "coffee": 0, "topping": 0
    },
    "복숭아": {
        "sweet": 1, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 1, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "패션후르츠": {
        "sweet": 1, "sour": 1, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 1, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "바나나": {
        "sweet": 1, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 1, "dairy": 0, "creamy": 1,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "블루베리": {
        "sweet": 1, "sour": 1, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 1, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "크림치즈": {
        "sweet": 0, "sour": 1, "bitter": 0,
        "savory": 1, "spicy": 0, "liquid": 0,
        "fruit": 0, "dairy": 1, "creamy": 1,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "흑임자": {
        "sweet": 0, "sour": 0, "bitter": 0,
        "savory": 1, "spicy": 0, "liquid": 0,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 1,
        "earthy": 1, "roasted": 1, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "쑥": {
        "sweet": 0, "sour": 0, "bitter": 1,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 1, "nutty": 0,
        "earthy": 1, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "밤": {
        "sweet": 1, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 0, "dairy": 0, "creamy": 1,
        "sparkling": 0, "herbal": 0, "nutty": 1,
        "earthy": 1, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "고구마": {
        "sweet": 1, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 0, "dairy": 0, "creamy": 1,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 1, "roasted": 1, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "곡물파우더": {
        "sweet": 0, "sour": 0, "bitter": 0,
        "savory": 1, "spicy": 0, "liquid": 0,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 1,
        "earthy": 1, "roasted": 1, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "청포도": {
        "sweet": 1, "sour": 1, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 1, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "코코넛": {
        "sweet": 1, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 1, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 0, "nutty": 1,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 0
    },
    "마시멜로": {
        "sweet": 1, "sour": 0, "bitter": 0,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 0, "dairy": 0, "creamy": 1,
        "sparkling": 0, "herbal": 0, "nutty": 0,
        "earthy": 0, "roasted": 0, "tea": 0,
        "coffee": 0, "topping": 1
    },
    "팥": {
    "sweet": 1, "sour": 0, "bitter": 0,
    "savory": 0, "spicy": 0, "liquid": 0,
    "fruit": 0, "dairy": 0, "creamy": 0,
    "sparkling": 0, "herbal": 0, "nutty": 0,
    "earthy": 1, "roasted": 0, "tea": 0,
    "coffee": 0, "topping": 1
    },
    "녹차": {
        "sweet": 0, "sour": 0, "bitter": 1,
        "savory": 0, "spicy": 0, "liquid": 0,
        "fruit": 0, "dairy": 0, "creamy": 0,
        "sparkling": 0, "herbal": 1, "nutty": 0,
        "earthy": 1, "roasted": 0, "tea": 1,
        "coffee": 0, "topping": 0
    }
}

MAX_INGREDIENTS = 5
VECTOR_SIZE = 8

TAG_COLUMNS = [
    "sweet", "sour", "bitter",
    "savory", "spicy", "liquid",
    "fruit", "dairy", "creamy",
    "sparkling", "herbal", "nutty",
    "earthy", "roasted", "tea",
    "coffee", "topping"
]

#레시피 하나를 XGBoost 입력 데이터로 만드는 함수
#재료별 벡터 + 맛 태그 + 마스크
def recipe_to_features(recipe, model, ingredient_tags):
    recipe= sorted(recipe)
    embeddings = []
    tag_list = []
    mask = []

    for i in range(MAX_INGREDIENTS):

        if i < len(recipe):
            ingredient = recipe[i]

            if ingredient in model.wv:
                embeddings.extend(model.wv[ingredient])
            else:
                embeddings.extend([0] * VECTOR_SIZE)

            tags = ingredient_tags[ingredient]
            tag_list.extend([tags[tag] for tag in TAG_COLUMNS])

            mask.append(1)

        else:
            embeddings.extend([0] * VECTOR_SIZE)
            tag_list.extend([0] * len(TAG_COLUMNS))

            mask.append(0)

    return np.array(embeddings + tag_list + mask)

#부정 샘플 만드는 함수들
def generate_random_negatives(train_recipes, all_recipes, target_num, model, random_state=42, existing_neg_sets=set()):
  rng = random.Random(random_state)

  all_recipe_sets = { tuple(sorted(recipe)) for recipe in all_recipes }
  train_ingredients = sorted(model.wv.index_to_key)
  recipe_sizes = [ len(recipe) for recipe in train_recipes ]
  size_counts = Counter(recipe_sizes)
  size_weights = [ count / len(recipe_sizes) for count in size_counts.values() ]
  size_targets = {
      size: int(weight * target_num)
      for size, weight in zip(size_counts.keys(), size_weights)
  }
  remaining = target_num - sum(size_targets.values())
  remainders = {
      size: (size_counts[size] / len(recipe_sizes) * target_num)
            - size_targets[size]
      for size in size_targets
  }
  for size in sorted(
      remainders,
      key=remainders.get,
      reverse=True
  )[:remaining]:
      size_targets[size] += 1

  train_neg_sets = set()

  for size, count in size_targets.items():
    generated = 0
    attempts = 0
    max_attempts = count * 1000

    while generated < count and attempts < max_attempts:
      attempts += 1
      candidate = tuple(sorted(
          rng.sample(train_ingredients, size)
      ))
      if(is_valid_negative(candidate, all_recipe_sets, existing_neg_sets | train_neg_sets)):
        train_neg_sets.add(candidate)
        generated += 1

  return train_neg_sets

def generate_low_similarity_negatives(train_recipes, all_recipes, target_num, model, random_state=42, existing_neg_sets=set()): 
  rng = random.Random(random_state)
  all_recipe_sets = { tuple(sorted(recipe)) for recipe in all_recipes }
  train_ingredients = sorted(model.wv.index_to_key)
  recipe_sizes = [ len(recipe) for recipe in train_recipes ]
  size_counts = Counter(recipe_sizes)
  size_weights = [ count / len(recipe_sizes) for count in size_counts.values() ]
  size_targets = {
      size: int(weight * target_num)
      for size, weight in zip(size_counts.keys(), size_weights)
  }
  remaining = target_num - sum(size_targets.values())
  remainders = {
      size: (size_counts[size] / len(recipe_sizes) * target_num)
            - size_targets[size]
      for size in size_targets
  }
  for size in sorted(
      remainders,
      key=remainders.get,
      reverse=True
  )[:remaining]:
      size_targets[size] += 1

  train_neg_sets = set()

  for size, count in size_targets.items():
    generated = 0
    attempts = 0
    candidate_num = count * 10
    max_attempts = count * 1000
    candidates = set()

    while len(candidates) < candidate_num and attempts < max_attempts:
      attempts += 1
      candidate = tuple(sorted(
          rng.sample(train_ingredients, size)
      ))
      if(is_valid_negative(candidate, all_recipe_sets, existing_neg_sets | train_neg_sets | candidates)):
        candidates.add(candidate)

    candidate_scores = {}
    for candidate in candidates:
      sims = [ model.wv.similarity(w1, w2) for w1, w2 in combinations(candidate, 2) ]
      avg_sim = sum(sims) / len(sims)
      min_sim = min(sims)
      sim_score = 0.5 * avg_sim + 0.5 * min_sim
      candidate_scores[candidate] = sim_score

    selected_candidates = [ recipe for recipe, score in sorted(candidate_scores.items(), key=lambda x: x[1])[:count]]
    train_neg_sets.update(selected_candidates)

  return train_neg_sets

def generate_mutated_negatives(train_recipes, all_recipes, target_num, model, random_state=42, existing_neg_sets=set()): 
  rng = random.Random(random_state)
  all_recipe_sets = { tuple(sorted(recipe)) for recipe in all_recipes }
  train_ingredients = sorted(model.wv.index_to_key)

  train_neg_sets = set()
  attempts = 0
  max_attempts = target_num * 1000

  while len(train_neg_sets) < target_num and attempts < max_attempts:
    attempts += 1
    recipe = list(rng.choice(train_recipes))
    replace_idx = rng.randrange(len(recipe))
    candidates = [ ing for ing in train_ingredients if ing not in recipe ]

    if not candidates:
      continue

    recipe[replace_idx] = rng.choice(candidates)
    candidate = tuple(sorted(recipe))

    if (is_valid_negative(candidate, all_recipe_sets, existing_neg_sets | train_neg_sets)):
      train_neg_sets.add(candidate)

  return train_neg_sets

def is_valid_negative(candidate, all_recipe_sets, negative_sets):
  if candidate in all_recipe_sets:
    return False
  if candidate in negative_sets:
    return False
  return True

#중복 레시피 제거
# 중복 레시피 제거
before_count = len(recipes)

recipes = list(dict.fromkeys(
    tuple(sorted(recipe)) for recipe in recipes
))

print(f"중복 제거 전: {before_count}개")
print(f"중복 제거 후: {len(recipes)}개")
print(f"제거된 레시피: {before_count - len(recipes)}개")

rng = random.Random(42)
rng.shuffle(recipes)

train_val_recipes, test_recipes = train_test_split(
    recipes,
    test_size=0.2,
    random_state=0
)

kf = KFold(n_splits=5, shuffle=True, random_state=0)
fold_results = []
train_ingredient_counts = Counter()
train_pair_counts = Counter()
val_ingredient_counts = Counter()
val_pair_counts = Counter()

for fold_idx, (train_idx, val_idx) in enumerate(kf.split(train_val_recipes)):
    train_recipes = [train_val_recipes[i] for i in train_idx]
    val_recipes = [train_val_recipes[i] for i in val_idx]

    w2v_train = Word2Vec(
        sentences=train_recipes,
        vector_size=VECTOR_SIZE,
        window=5,
        min_count=1,
        sg=1,
        negative=10,
        min_alpha=0.01,
        sample=0.1,
        ns_exponent=0.75,
        shrink_windows=False,
        epochs=50,
        seed=42,
        workers=1
    )

    q, r = divmod(len(train_recipes) * 2, 3)
    target_nums = [q + 1] * r + [q] * (3 - r)

    train_neg_sets = set()
    random_negs = generate_random_negatives(train_recipes, recipes, target_nums[0], w2v_train)
    train_neg_sets.update(random_negs)
    low_sim_negs = generate_low_similarity_negatives(train_recipes, recipes, target_nums[1], w2v_train, existing_neg_sets=train_neg_sets)
    train_neg_sets.update(low_sim_negs)
    mutation_negs = generate_mutated_negatives(train_recipes, recipes, target_nums[2], w2v_train, existing_neg_sets=train_neg_sets)
    train_neg_sets.update(mutation_negs)

    train_pos_recipes = [ tuple(sorted(recipe)) for recipe in train_recipes ]
    train_neg_recipes = sorted(train_neg_sets)
    train_data = train_pos_recipes + train_neg_recipes

    X_train = np.array([ recipe_to_features(recipe, w2v_train, ingredient_tags) for recipe in train_data ])
    y_train = np.array([1] * len(train_pos_recipes) + [0] * len(train_neg_recipes))

    q, r = divmod(len(val_recipes) * 2, 2)
    target_nums = [q + 1] * r + [q] * (2 - r) 

    val_neg_sets = set()
    random_negs = generate_random_negatives(val_recipes, recipes, target_nums[0], w2v_train, existing_neg_sets=train_neg_sets)
    val_neg_sets.update(random_negs)
    mutation_negs = generate_mutated_negatives(val_recipes, recipes, target_nums[1], w2v_train, existing_neg_sets=train_neg_sets | val_neg_sets)
    val_neg_sets.update(mutation_negs)

    val_pos_recipes = [ tuple(sorted(recipe)) for recipe in val_recipes ]
    val_neg_recipes = sorted(val_neg_sets)
    val_data = val_pos_recipes + val_neg_recipes

    X_val = np.array([ recipe_to_features(recipe, w2v_train, ingredient_tags) for recipe in val_data ])
    y_val = np.array([1] * len(val_pos_recipes) + [0] * len(val_neg_recipes))   

    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=3,
        gamma=1,
        learning_rate=0.01,
        min_child_weight=1,
        reg_lambda=10,
        reg_alpha=1,
        random_state=42,
        subsample=0.6,
        colsample_bytree=0.6,
        scale_pos_weight=2.5,
        eval_metric="logloss",
        early_stopping_rounds=20
    )

    xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    val_prob = xgb.predict_proba(X_val)[:, 1]
    val_auc = roc_auc_score(y_val, val_prob)
    val_accuracy = accuracy_score(y_val, (val_prob >= 0.5).astype(int))

    print(f"\n{fold_idx + 1}번 폴드 결과")

    train_prob = xgb.predict_proba(X_train)[:, 1]
    train_auc = roc_auc_score(y_train, train_prob)
    print(f"Train AUC: {train_auc: .4f}")
    print(f"Val AUC: {val_auc: .4f}")
    print(f"Val Accuracy(0.5 기준): {val_accuracy: .4f}")

    y_pred = xgb.predict(X_val)
    y_prob = xgb.predict_proba(X_val)[:, 1]
    print("\n혼동 행렬")
    print(confusion_matrix(y_val, y_pred))

    for recipe in train_recipes:   
        for ingredient in recipe:
            train_ingredient_counts[ingredient] += 1
        for pair in combinations(sorted(set(recipe)), 2):
            train_pair_counts[pair] += 1

    for recipe in val_recipes:
        for ingredient in recipe:
            val_ingredient_counts[ingredient] += 1
        for pair in combinations(sorted(set(recipe)), 2):
            val_pair_counts[pair] += 1

    embedding_end = MAX_INGREDIENTS * VECTOR_SIZE
    tag_end = embedding_end + MAX_INGREDIENTS * len(TAG_COLUMNS)
    mask_end = tag_end + MAX_INGREDIENTS

    no_tag_idx = (
        list(range(embedding_end))
        + list(range(tag_end, mask_end))
    )

    X_train_no_tag = X_train[:, no_tag_idx]
    X_val_no_tag = X_val[:, no_tag_idx]

    xgb_no_tag = XGBClassifier(
        n_estimators=300,
        max_depth=3,
        gamma=1,
        learning_rate=0.01,
        min_child_weight=1,
        reg_lambda=10,
        reg_alpha=1,
        random_state=42,
        subsample=0.6,
        colsample_bytree=0.6,
        scale_pos_weight=2.5,
        eval_metric="logloss",
        early_stopping_rounds=20
    )
    xgb_no_tag.fit(X_train_no_tag, y_train, eval_set=[(X_val_no_tag, y_val)], verbose=False)

    explainer = shap.TreeExplainer(xgb)
    shap_values = explainer.shap_values(X_val)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    embedding_contribution = mean_abs_shap[:40].sum()
    tag_contribution = mean_abs_shap[40:125].sum()
    total = mean_abs_shap.sum()

    print("\nSHAP 분석 결과")
    print(f"임베딩 차원 기여도 합: {embedding_contribution:.4f}")
    print(f"태그 차원 기여도 합: {tag_contribution:.4f}")
    print(f"임베딩 비중: {embedding_contribution/total:.2%}")
    print(f"태그 비중: {tag_contribution/total:.2%}")

    no_tag_prob = xgb_no_tag.predict_proba(X_val_no_tag)[:, 1]
    no_tag_auc = roc_auc_score(y_val, no_tag_prob)

    print(f"\n태그 없이 학습한 모델 Val AUC: {no_tag_auc:.4f}")
    print(f"전체 피처 모델 Val AUC: {val_auc:.4f}")

check_recipes = [
    ('오렌지', '탄산수'),
    ('딸기', '레몬', '민트', '탄산수'),
    ('꿀', '요거트', '청포도'),
    ('얼음', '청포도', '홍차'),
    ('꿀', '우유', '흑임자'),
    ('얼그레이', '우유', '휘핑크림'),
    ('복숭아', '탄산수'),
    ('밤', '우유')
]

print("\n8개 레시피 재료 등장 횟수 분석")
for idx, recipe in enumerate(check_recipes):
    if(idx == 0):
       print("\n라벨1을 라벨0으로 확실하게 틀린 것")
    if(idx == 4): 
       print("\n라벨1을 라벨0으로 아깝게 틀린 것")

    print("\n재료별 등장 횟수:")
    for ingredient in recipe:
        print(f"{ingredient}: Train - {train_ingredient_counts[ingredient]}, Val - {val_ingredient_counts[ingredient]}")

    print("\n재료 쌍별 동시 등장 횟수:")
    for pair in combinations(sorted(set(recipe)), 2):
        print(f"{pair}: Train - {train_pair_counts[pair]}, Val - {val_pair_counts[pair]}")

booster = xgb.get_booster()
gain_scores = booster.get_score(importance_type='gain')
weight_scores = booster.get_score(importance_type='weight')

fi_df = pd.DataFrame({
    'gain': pd.Series(gain_scores),
    'weight': pd.Series(weight_scores)
}).fillna(0).sort_values(by='gain', ascending=False)

print("\nXGBoost 피처 중요도 TOP 5(Gain 기준)")
print(fi_df.head(5))

check_ingredients = ['딸기', '에스프레소', '고구마', '레몬', '캐모마일']

for ingredient in check_ingredients:
    if ingredient in w2v_train.wv:
        print(f"\n[{ingredient}]와 유사한 재료 Top 5")
        for similar_word, score in w2v_train.wv.most_similar(ingredient, topn=5):
            print(f"  {similar_word}: {score:.4f}")

check_ingredients = [['딸기', '휘핑크림'], ['레몬', '유자'], ['고구마', '쑥'], ['사과', '유자'], ['곡물파우더', '흑임자'], ['코코넛', '패션후르츠']]

for item in check_ingredients:
    context = item if isinstance(item, list) else [item]
    if all(ing in w2v_train.wv for ing in context):
        print(f"\n{context} 예측 Top 5")
        predictions = w2v_train.predict_output_word(context, topn=5)
        for word, prob in predictions:
            print(f"  {word}: {prob:.4f}")

vectors = w2v_train.wv.vectors
print(f"\n전체 벡터(입력층) 표준편차: {vectors.std():.6f}")
output_weights = w2v_train.syn1neg
print(f"출력층 가중치 표준편차: {output_weights.std():.6f}\n")

#train_val_recipes 전체로 재학습(w2v_train이랑 설정 통일)
w2v_full = Word2Vec(
    sentences=train_val_recipes,
    vector_size=VECTOR_SIZE,
    window=5,
    min_count=1,
    sg=1,
    negative=10,
    min_alpha=0.01,
    sample=0.1,
    ns_exponent=0.75,
    shrink_windows=False,
    epochs=50,
    seed=42,
    workers=1
)

q, r = divmod(len(train_val_recipes) * 2, 3)
target_nums = [q + 1] * r + [q] * (3 - r)

trainval_neg_sets = set()
trainval_neg_sets.update(generate_random_negatives(train_val_recipes, recipes, target_nums[0], w2v_full))
trainval_neg_sets.update(generate_low_similarity_negatives(train_val_recipes, recipes, target_nums[1], w2v_full, existing_neg_sets=trainval_neg_sets))
trainval_neg_sets.update(generate_mutated_negatives(train_val_recipes, recipes, target_nums[2], w2v_full, existing_neg_sets=trainval_neg_sets))

trainval_pos_recipes = [ tuple(sorted(recipe)) for recipe in train_val_recipes ]
trainval_neg_recipes = sorted(trainval_neg_sets)
trainval_data = trainval_pos_recipes + trainval_neg_recipes

X_trainval = np.array([ recipe_to_features(recipe, w2v_full, ingredient_tags) for recipe in trainval_data ])
y_trainval = np.array([1] * len(trainval_pos_recipes) + [0] * len(trainval_neg_recipes))

#xgb랑 설정 통일
xgb_test = XGBClassifier(
    n_estimators=300,
    max_depth=3,
    gamma=1,
    learning_rate=0.01,
    min_child_weight=1,
    reg_lambda=10,
    reg_alpha=1,
    random_state=42,
    subsample=0.7,
    colsample_bytree=0.8,
    scale_pos_weight=2.5,
    eval_metric="logloss",
)

xgb_test.fit(X_trainval, y_trainval)

q, r = divmod(len(test_recipes) * 2, 2)
target_nums = [q + 1] * r + [q] * (2 - r)

test_neg_sets = set()
random_negs = generate_random_negatives(test_recipes, recipes,  target_nums[0], w2v_full, existing_neg_sets=trainval_neg_sets)
test_neg_sets.update(random_negs)
mutation_negs = generate_mutated_negatives(test_recipes, recipes, target_nums[1], w2v_full, existing_neg_sets=trainval_neg_sets | test_neg_sets)
test_neg_sets.update(mutation_negs)

test_pos_recipes = [ tuple(sorted(recipe)) for recipe in test_recipes ]
test_neg_recipes = sorted(test_neg_sets)
test_data = test_pos_recipes + test_neg_recipes

X_test = np.array([ recipe_to_features(recipe, w2v_full, ingredient_tags) for recipe in test_data ])
y_test = np.array([1] * len(test_pos_recipes) + [0] * len(test_neg_recipes))

#테스트 수행 (최종 하이퍼파라미터 확정 후 주석 해제)
y_pred = xgb_test.predict(X_test)
y_prob = xgb_test.predict_proba(X_test)[:, 1]
test_auc = roc_auc_score(y_test, y_prob)
test_accuracy = accuracy_score(y_test, (y_prob >= 0.5).astype(int))
print("\nTest AUC:", test_auc)
print("Test Accuracy(0.5 기준):", test_accuracy)
print("\n혼동 행렬")
print(confusion_matrix(y_test, y_pred))
print("\n상세 리포트")
print(classification_report(y_test, y_pred))
print(f"PR-AUC: {average_precision_score(y_test, y_prob):.4f}")

#전체 레시피로 Word2Vec 학습(xgb에 쓸 모델, w2v_train이랑 설정 통일)
w2v_final = Word2Vec(
    sentences=recipes,
    vector_size=VECTOR_SIZE,
    window=5,
    min_count=1,
    sg=0,
    sample=0,
    ns_exponent=0,
    epochs=50,
    seed=42,
    workers=1
)

q, r = divmod(len(recipes) * 2, 3)
target_nums = [q + 1] * r + [q] * (3 - r)

all_neg_sets = set()
all_neg_sets.update(generate_random_negatives(recipes, recipes, target_nums[0], model=w2v_final))
all_neg_sets.update(generate_low_similarity_negatives(recipes, recipes, target_nums[1], model=w2v_final, existing_neg_sets=all_neg_sets))
all_neg_sets.update(generate_mutated_negatives(recipes, recipes, target_nums[2], model=w2v_final, existing_neg_sets=all_neg_sets))

all_pos_recipes = [ tuple(sorted(recipe)) for recipe in recipes ]
all_neg_recipes = sorted(all_neg_sets)
all_data = all_pos_recipes + all_neg_recipes

X_all = np.array([ recipe_to_features(recipe, w2v_final, ingredient_tags) for recipe in all_data ])
y_all = np.array([1] * len(all_pos_recipes) + [0] * len(all_neg_recipes))

# xgb_final = XGBClassifier(
#     n_estimators=300,
#     max_depth=3,
#     learning_rate=0.01,
#     min_child_weight=3,
#     reg_lambda=5,
#     random_state=42,
#     subsample=0.8,
#     colsample_bytree=0.8,
#     scale_pos_weight=2.0,
#     eval_metric="logloss"
# )
# xgb_final.fit(X_all, y_all)

#most_similar용
w2v_similar = Word2Vec(
    sentences=recipes,
    vector_size=8,
    window=MAX_INGREDIENTS,
    min_count=1,
    sample=0,
    ns_exponent=0,
    sg=1,
    epochs=30,
    seed=42,
    workers=1
)

w2v_predict = Word2Vec(
    sentences=recipes,
    vector_size=VECTOR_SIZE,
    window=MAX_INGREDIENTS,
    min_count=1,
    sample=0,
    ns_exponent=0,
    sg=0,
    epochs=100,
    seed=42,
    workers=1
)

#최종 서비스용 모델 저장
if(MODEL_SAVE):
    Path("models").mkdir(exist_ok=True)
    w2v_final.save("models/word2vec_final.model")
    w2v_similar.save("models/word2vec_similar.model")
    w2v_predict.save("models/word2vec_predict.model")