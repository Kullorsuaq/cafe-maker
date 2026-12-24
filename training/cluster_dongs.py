import numpy as np
import pandas as pd
from back.db.connection import get_conn
from back.db.schema import init_db
from back.db.writer import insert_or_replace
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib
from pathlib import Path

"""
상권 군집화(K-means)
python -m training.cluster_dongs(최상위 폴더에서)
"""

conn = get_conn()
init_db(conn)

quarter = "20261"
MODEL_SAVE = False

stor_df = pd.read_sql("select * from commercial_raws where stdr_yyqu_cd = ?",
                  conn, params=(quarter,))
fp_df = pd.read_sql("select * from floating_population_raws where stdr_yyqu_cd = ?",
                  conn, params=(quarter,))
fp_df = fp_df.set_index("adstrd_cd")
wp_df = pd.read_sql("select * from working_population_raws where stdr_yyqu_cd = ?",
                  conn, params=(quarter,))
wp_df = wp_df.set_index("adstrd_cd")

#상권 데이터 다루기
#업종 카테고리 단순화
#카페 - 경쟁 강도
#음식	- 먹자골목
#교육	-	학생·주민 많은 곳
#오피스	- 직장인 상권
#유흥	-	밤 상권
#소매	- 쇼핑 상권
#생활서비스	- 주거 생활권
def to_category(code):
    prefix, n = code[:3], int(code[3:])
    if prefix == "CS1":
        return "cafe" if n == 10 else "food"
    if prefix == "CS2":
        if 1 <= n <= 5 or n == 38: return "education"
        if 10 <= n <= 15: return "office"
        if 16 <= n <= 22 or 31 <= n <= 33 or n == 39: return "nightlife"
        return "living_service"
    if prefix == "CS3":
        if n in (18, 19, 22, 23): return "living_service"   # 병원, 미용
        return "retail"
    return "etc"

stor_df["category"] = stor_df["svc_induty_cd"].apply(to_category)
stor_pv = stor_df.pivot_table(index="adstrd_cd", columns="category", values="similr_induty_stor_co", fill_value=0, aggfunc="sum")
stor_total = stor_pv.sum(axis=1)
stor_ratio = stor_pv.div(stor_total, axis=0).add_suffix("_ratio")

#업종 피벗과 전체 점포 수 log 합치기
stor_ratio["stor_total_log"] = np.log1p(stor_total)

#프랜차이즈 비중
stor_cf_df = stor_df[stor_df["svc_induty_cd"] == "CS100010"] #카페
stor_cf_df["stor_cf_ratio"] = (stor_cf_df["frc_stor_co"] / stor_cf_df["similr_induty_stor_co"]).fillna(0)
stor_cf_df = stor_cf_df[["adstrd_cd", "stor_cf_ratio"]]
stor_cf_df = stor_cf_df.set_index("adstrd_cd")
stor_ratio = stor_ratio.join(stor_cf_df).fillna(0)

#직장인구 / 유동인구 비중
wp_ratio = (wp_df["tot_wrc_popltn_co"] / fp_df["tot_flpop_co"]).fillna(0).to_frame("wp_ratio")

#출근/점심/밤/주말 유동인구 비중
tmzon_cols = ["tmzon_06_11_flpop_co", "tmzon_11_14_flpop_co", "tmzon_17_21_flpop_co", "tmzon_21_24_flpop_co"]

tmzon_ratio = fp_df[tmzon_cols].div(fp_df["tot_flpop_co"], axis=0).fillna(0)

tmzon_ratio = tmzon_ratio.rename(columns={
    "tmzon_06_11_flpop_co": "tmzon_commute_ratio",
    "tmzon_11_14_flpop_co": "tmzon_lunch_ratio",
})

tmzon_ratio["tmzon_night_ratio"] = tmzon_ratio["tmzon_17_21_flpop_co"] + tmzon_ratio["tmzon_21_24_flpop_co"]

tmzon_ratio["weekend_ratio"] = ((fp_df["sat_flpop_co"] + fp_df["sun_flpop_co"]) / fp_df["tot_flpop_co"]).fillna(0)

tmzon_ratio = tmzon_ratio[["tmzon_commute_ratio", "tmzon_lunch_ratio",
                           "tmzon_night_ratio", "weekend_ratio"]]

#유동인구 연령대 비중(일단 10대는 뺌)
age_cols = ["agrde_20_flpop_co", "agrde_30_flpop_co",
            "agrde_40_flpop_co", "agrde_50_flpop_co", "agrde_60_above_flpop_co"]

apt_ratio = fp_df[age_cols].div(fp_df["tot_flpop_co"], axis=0).fillna(0)

age_ratio = apt_ratio.rename(columns={
    "agrde_20_flpop_co": "agrde_20_ratio"
})

age_ratio["agrde_3040_ratio"] = age_ratio["agrde_30_flpop_co"] + age_ratio["agrde_40_flpop_co"]
age_ratio["agrde_5060_ratio"] = age_ratio["agrde_50_flpop_co"] + age_ratio["agrde_60_above_flpop_co"]

age_ratio = age_ratio[["agrde_20_ratio", "agrde_3040_ratio", "agrde_5060_ratio"]]

dong_features = (stor_ratio
           .join(tmzon_ratio)
           .join(age_ratio)
           .join(wp_ratio))


#상관관계 분석해 중복 특성 제거
corr = dong_features.corr()
print(corr.round(2))

upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
pairs = upper.stack()
print(pairs[pairs.abs() > 0.8]) #tmzon_lunch_ratio  weekend_ratio    0.851406(그냥 둘 다 냅두기로 결정)

scaler = StandardScaler()

X_Scaled = scaler.fit_transform(dong_features)

#실루엣 검사 - 2가 제일 높음(의미X)
# for k in range(2, 7):
#     km = KMeans(n_clusters=k, n_init=10, random_state=42)
#     labels = km.fit_predict(X_Scaled)
#     score = silhouette_score(X_Scaled, labels)
#     print(f"k={k}: {score:.3f}")

km = KMeans(n_clusters=5, n_init=10, random_state=42)
labels = km.fit_predict(X_Scaled)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
print(pd.Series(labels).value_counts().sort_index())

print(dong_features.groupby(labels).mean().round(2).T)
"""
20261 군집화 결과
0 - 소매 비중이 다른 그룹보다 높음, 점포 수 많음 -> 쇼핑/시장 상권
1 - 10대 비중 높음(추측), 교육 비중이 다른 그룹보다 높음 -> 학원가 상권(점포 수가 적으니 학원 상가가 있는 아파트 단지)
2 - 젊은이들 비중 높음, 음식점 비중 높음, 카페 중 프랜차이즈 비중 적음 -> 개인카페(감성카페) 많은 젊은 번화가
3 - 50~60대(중장년) 비중 높음, 생활 서비스 비중 높음, 204개 -> 주거지 상권 
4 - 오피스 비중이 다른 그룹보다 높음, 점심은 최고, 주말은 최저 -> 오피스 상권

실제 동네로 확인하기
예측 - 대치동 1번, 서교동/성수동/혜화/이태원 2번✅
"""
names = pd.read_sql("SELECT adstrd_cd, adstrd_cd_nm FROM dongs", conn).set_index("adstrd_cd")

result = names.join(pd.Series(labels, index=dong_features.index, name="cluster"))

for c in range(5):
    print(c, result[result["cluster"] == c]["adstrd_cd_nm"].head(15).tolist())

print(result[result["adstrd_cd_nm"].str.contains("대치|서교")])

#모델, 스케일러, 특성 순서 저장
if MODEL_SAVE : 
    Path("models").mkdir(exist_ok=True)
    joblib.dump(scaler, "models/dong_scaler.pkl")
    joblib.dump(km, "models/dong_kmeans.pkl")
    joblib.dump(list(dong_features.columns), "models/dong_feature_cols.pkl")

    #군집, 군집화 결과 저장
    cluster_names = {
        0 : "쇼핑·시장 상권",
        1 : "학원가·가족 거주지",
        2 : "젊은 번화가",
        3 : "생활밀착 주거지",
        4 : "오피스 상권"
    }

    dong_clusters = pd.DataFrame({
        "adstrd_cd": dong_features.index,
        "cluster_id": labels,
    })
    dong_clusters["cluster_name"] = dong_clusters["cluster_id"].map(cluster_names)

    dong_clusters.to_sql("dong_clusters", conn, if_exists="append", index=False, method=insert_or_replace)

    #dong_features에 스케일링 전 데이터 넣기
    dong_features["stdr_yyqu_cd"] = quarter
    dong_features.to_sql("dong_features", conn, if_exists="append", index=True, method=insert_or_replace)

    conn.commit()
    print(pd.read_sql("select * from dong_clusters limit 5", conn))