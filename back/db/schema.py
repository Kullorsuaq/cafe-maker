def init_db(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS dongs (
            adstrd_cd TEXT PRIMARY KEY,
            adstrd_cd_nm TEXT
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS commercial_raws (
            stdr_yyqu_cd TEXT,
            adstrd_cd TEXT,
            svc_induty_cd TEXT,
            svc_induty_cd_nm TEXT,
            similr_induty_stor_co INT,
            stor_co INT,
            frc_stor_co INT,
            opbiz_rt FLOAT,
            opbiz_stor_co INT,
            clsbiz_rt FLOAT,
            clsbiz_stor_co INT,
            PRIMARY KEY (stdr_yyqu_cd, adstrd_cd, svc_induty_cd)
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS floating_population_raws (
            stdr_yyqu_cd TEXT,
            adstrd_cd TEXT,
            tot_flpop_co INT,
            ml_flpop_co INT,
            fml_flpop_co INT,
            agrde_10_flpop_co INT,
            agrde_20_flpop_co INT,
            agrde_30_flpop_co INT,
            agrde_40_flpop_co INT,
            agrde_50_flpop_co INT,
            agrde_60_above_flpop_co INT,
            tmzon_00_06_flpop_co INT,
            tmzon_06_11_flpop_co INT,
            tmzon_11_14_flpop_co INT,
            tmzon_14_17_flpop_co INT,
            tmzon_17_21_flpop_co INT,
            tmzon_21_24_flpop_co INT,
            mon_flpop_co INT,
            tues_flpop_co INT,
            wed_flpop_co INT,
            thur_flpop_co INT,
            fri_flpop_co INT,
            sat_flpop_co INT,
            sun_flpop_co INT,
            PRIMARY KEY (stdr_yyqu_cd, adstrd_cd)
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS working_population_raws (
            stdr_yyqu_cd TEXT,
            adstrd_cd TEXT,
            tot_wrc_popltn_co INT,
            ml_wrc_popltn_co INT,
            fml_wrc_popltn_co INT,
            agrde_10_wrc_popltn_co INT,
            agrde_20_wrc_popltn_co INT,
            agrde_30_wrc_popltn_co INT,
            agrde_40_wrc_popltn_co INT,
            agrde_50_wrc_popltn_co INT,
            agrde_60_above_wrc_popltn_co INT,
            mag_10_wrc_popltn_co INT,	
            mag_20_wrc_popltn_co INT,	
            mag_30_wrc_popltn_co INT,	
            mag_40_wrc_popltn_co INT,	
            mag_50_wrc_popltn_co INT,	
            mag_60_above_wrc_popltn_co INT,	
            fag_10_wrc_popltn_co INT,	
            fag_20_wrc_popltn_co INT,	
            fag_30_wrc_popltn_co INT,	
            fag_40_wrc_popltn_co INT,	
            fag_50_wrc_popltn_co INT,	
            fag_60_above_wrc_popltn_co INT,
            PRIMARY KEY (stdr_yyqu_cd, adstrd_cd)
        )
    """)


    conn.execute("""
        CREATE TABLE IF NOT EXISTS resident_population_raws (
            stdr_yyqu_cd TEXT,
            adstrd_cd TEXT,
            tot_repop_co INT,
            ml_repop_co INT,
            fml_repop_co INT,
            agrde_10_repop_co INT,
            agrde_20_repop_co INT,
            agrde_30_repop_co INT,
            agrde_40_repop_co INT,
            agrde_50_repop_co INT,
            agrde_60_above_repop_co INT,
            mag_10_repop_co INT,	
            mag_20_repop_co INT,	
            mag_30_repop_co INT,	
            mag_40_repop_co INT,	
            mag_50_repop_co INT,	
            mag_60_above_repop_co INT,	
            fag_10_repop_co INT,	
            fag_20_repop_co INT,	
            fag_30_repop_co INT,	
            fag_40_repop_co INT,	
            fag_50_repop_co INT,	
            fag_60_above_repop_co INT,
            tot_hshld_co INT,
            apt_hshld_co INT,
            non_apt_hshld_co INT,
            PRIMARY KEY (stdr_yyqu_cd, adstrd_cd)
        )
    """)

    #스케일링 전 값 넣음
    conn.execute("""
        CREATE TABLE IF NOT EXISTS dong_features (
            stdr_yyqu_cd         TEXT,
            adstrd_cd            TEXT,
            cafe_ratio           REAL,
            education_ratio      REAL,
            food_ratio           REAL,
            living_service_ratio REAL,
            nightlife_ratio      REAL,
            office_ratio         REAL,
            retail_ratio         REAL,
            stor_total_log       REAL,
            stor_cf_ratio        REAL,
            tmzon_commute_ratio  REAL,
            tmzon_lunch_ratio    REAL,
            tmzon_night_ratio    REAL,
            weekend_ratio        REAL,
            agrde_20_ratio       REAL,
            agrde_3040_ratio     REAL,
            agrde_5060_ratio     REAL,
            wp_ratio             REAL,
            PRIMARY KEY (stdr_yyqu_cd, adstrd_cd)
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS dong_clusters (
            adstrd_cd    TEXT,
            cluster_id   INT,
            cluster_name TEXT,
            PRIMARY KEY (adstrd_cd)
        )
    """)

    conn.commit()