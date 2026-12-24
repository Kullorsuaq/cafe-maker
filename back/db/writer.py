#pandas to_sql(method=)에 넘기는 콜백 함수들
def insert_or_ignore(table, conn, keys, data_iter):
    cols = ", ".join(keys)
    marks = ", ".join(["?"] * len(keys))
    sql = f"INSERT OR IGNORE INTO {table.name} ({cols}) VALUES ({marks})"
    conn.executemany(sql, data_iter)

def insert_or_replace(table, conn, keys, data_iter):
    cols = ", ".join(keys)
    marks = ", ".join(["?"] * len(keys))
    sql = f"INSERT OR REPLACE INTO {table.name} ({cols}) VALUES ({marks})"
    conn.executemany(sql, data_iter)