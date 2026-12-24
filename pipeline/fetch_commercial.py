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

#keep 목록에 있는 컬럼만 빼고 전부 숫자로
def to_numeric_except(df, keep): 
    num_cols = df.columns.difference(keep)
    df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")
    return df

def fetch_seoul(service, quarter):
    base = f"http://openapi.seoul.go.kr:8088/{DONG_API_KEY}/json"
    total = int(requests.get(f"{base}/{service}/1/1/{quarter}").json()[service]["list_total_count"])
    print(f"{service} 행 개수: {total}")
    rows = []
    for start in range(1, total+1, 1000):
        end = min(start + 999, total)
        data = requests.get(f"{base}/{service}/{start}/{end}/{quarter}").json()
        rows += data[service]["row"]
    return pd.DataFrame(rows).rename(columns=str.lower)

def main(quarter):
    conn = get_conn()
    init_db(conn)

    base = f"http://apis.data.go.kr/B553077/api/open/sdsc2/storeListInRadius?serviceKey={COMMERCIAL_API_KEY}&radius=200&cx=126.905957&cy=37.470338&type=json"
    response = requests.get(base).json()
    items = response["body"]["items"]

    commercial_counts = Counter(item["indsSclsNm"] for item in items)

    #행정동-상권데이터 받아오기
    dong_commercial_df = fetch_seoul("VwsmAdstrdStorW", quarter)

    #행정동 코드, 행정동 코드명 -> dongs 테이블로 저장
    dongs_df = (dong_commercial_df[["adstrd_cd", "adstrd_cd_nm"]]
                .drop_duplicates().reset_index(drop=True))

    dongs_df.to_sql("dongs", conn, if_exists="append", index=False,
            method=insert_or_ignore)

    #행정동-상권 데이터 -> commercial_raws 테이블로 저장
    key_cols = ["stdr_yyqu_cd", "adstrd_cd", "adstrd_cd_nm", "svc_induty_cd", "svc_induty_cd_nm"]

    dong_commercial_df = to_numeric_except(dong_commercial_df, key_cols)

    (dong_commercial_df.drop(columns=["adstrd_cd_nm"])
            .to_sql("commercial_raws", conn, if_exists="append", index=False,
            method=insert_or_replace))

    #행정동-길단위인구 데이터 -> floating_population_raws 테이블로 저장
    dong_fp_df = fetch_seoul("VwsmAdstrdFlpopW", quarter)

    key_cols = ["stdr_yyqu_cd", "adstrd_cd", "adstrd_cd_nm"]

    dong_fp_df = to_numeric_except(dong_fp_df, key_cols)

    (dong_fp_df.drop(columns=["adstrd_cd_nm"])
            .to_sql("floating_population_raws", conn, if_exists="append", index=False,
            method=insert_or_replace))

    #행정동-직장인구 데이터 -> working_population_raws 테이블로 저장
    dong_wp_df = fetch_seoul("VwsmAdstrdWrcPopltnW", quarter)

    dong_wp_df = to_numeric_except(dong_wp_df, key_cols)

    (dong_wp_df.drop(columns=["adstrd_cd_nm"])
            .to_sql("working_population_raws", conn, if_exists="append", index=False,
            method=insert_or_replace))

    #행정동-상주인구 데이터 -> resident_population_raws 테이블로 저장
    dong_rp_df = fetch_seoul("VwsmAdstrdRepopW", quarter)

    dong_rp_df = to_numeric_except(dong_rp_df, key_cols)

    (dong_rp_df.drop(columns=["adstrd_cd_nm"])
            .to_sql("resident_population_raws", conn, if_exists="append", index=False,
            method=insert_or_replace))

    conn.commit()
    conn.close()

if __name__ == "__main__":
    quarter = int(sys.argv[1]) 
    main(quarter)
#python -m pipeline.fetch_commercial 20262처럼 넣어줘야 숫자 넣어줘야 함