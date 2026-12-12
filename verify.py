import sys

import duckdb
from recsys import DATA


def check(suffix):
    db = duckdb.connect()
    db.execute("set threads=4")
    db.execute("set memory_limit='4GB'")
    db.execute("set enable_progress_bar=false")
    db.execute(f"create view q as select * from '{DATA}/requests{suffix}.parquet'")
    db.execute(f"""create view ans as select * from read_csv('answer{suffix}.csv',
        header=true,all_varchar=true)""")
    assert [c[0] for c in db.execute("describe ans").fetchall()] == ["request_id","item_ids"]
    assert db.execute("""select count(*) from (select request_id from q
        except all select request_id from ans)""").fetchone()[0] == 0
    assert db.execute("select (select count(*) from ans)=(select count(*) from q)").fetchone()[0]
    db.execute("""create temp table rec as select request_id, user_id, anchor_item_id,
        anchor_view_offset_us,unnest(string_split(item_ids,' '))::bigint item_id
        from ans join q using(request_id) where item_ids is not null""")
    db.execute(f"create view cat as select * from '{DATA}/catalog.parquet'")
    bad = db.execute("""select count(*) from rec r join cat a on a.item_id=r.anchor_item_id
        left join cat c on c.item_id=r.item_id where c.item_id is null or a.item_id=c.item_id
        or (a.microcat_id,a.region_id)<>(c.microcat_id,c.region_id)""").fetchone()[0]
    assert not bad, bad
    assert not db.execute(f"""select count(*) from rec r semi join
        '{DATA}/history.parquet' h on r.user_id=h.user_id and r.item_id=h.item_id
        and h.event_type='first_text_message'""").fetchone()[0]
    counts = db.execute("""select n,count(*) from (select q.request_id,count(r.item_id) n,
        count(distinct r.item_id) d from q left join rec r using(request_id)
        group by q.request_id) where case when n<>d or n>10 then error('invalid list') else true end
        group by n order by n""").fetchall()
    print(f"answer{suffix}.csv length histogram: {counts}")
    db.execute("""create temp table short_queries as select q.* from q
        left join (select request_id,count(*) n from rec group by request_id) sizes
        using(request_id) where coalesce(n,0)<10""")
    missing = db.execute(f"""with possible as (
        select q.request_id,q.user_id,q.anchor_view_offset_us,c.item_id
        from short_queries q join cat a on a.item_id=q.anchor_item_id
        join cat c on c.microcat_id=a.microcat_id and c.region_id=a.region_id
        where c.item_id<>a.item_id
    ) select count(*) from possible p anti join rec r using(request_id,item_id)
        anti join '{DATA}/history.parquet' h on p.user_id=h.user_id and p.item_id=h.item_id
        and h.event_type='first_text_message'""").fetchone()[0]
    assert missing == 0, missing
    db.close()


if __name__ == "__main__":
    check("_extra" if "--extra" in sys.argv else "")

