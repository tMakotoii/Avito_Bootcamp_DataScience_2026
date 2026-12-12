from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import json
import math
import tempfile
import argparse

import duckdb
import polars as pl
import numpy as np

DAY = 86_400_000_000
HOUR = DAY // 24
CONTACT_WEIGHT = 1
DATA = Path("dataset") if Path("dataset").is_dir() else Path("../dataset")


def partition(db, folder, table, query):
    db.execute(f"""copy (select *, hash(microcat_id,region_id)%32 as shard
        from ({query})) to '{folder}/{table}'
        (format parquet, partition_by(shard))""")


def prepare(db, folder):
    db.execute(f"create view cat as select * from '{DATA}/catalog.parquet'")
    db.execute(f"create view history as select * from '{DATA}/history.parquet'")
    db.execute(f"create view req as select * from '{DATA}/requests_extra.parquet'")
    partition(db, folder, "cat", "select * from cat")
    partition(db, folder, "events", """select h.user_id,h.item_id,
        h.event_time_offset_us as t,h.event_type as e,c.microcat_id,c.region_id
        from history h join cat c using(item_id)""")
    partition(db, folder, "queries", """select q.*, c.microcat_id,c.region_id
        from req q left join cat c on c.item_id=q.anchor_item_id""")
    return db.execute("select min(anchor_view_offset_us) from req").fetchone()[0], db.execute(
        "select max(event_time_offset_us) from history").fetchone()[0] - DAY


def build_index(db, cutoff, seeds=None):
    db.execute("""create or replace temp table past as select * from events
        where t < ?""", [cutoff])
    popularity = dict(db.execute(f"""with activity as (
        select item_id,count(*) n,
            sum(case e when 'favorite' then 3 when 'first_text_message' then 15 else 1 end
                * exp(-({cutoff}-t)/{5*DAY}.0)) recent,
            count(*) filter(where e='first_text_message') contacts
        from past group by item_id)
        select item_id,recent*(contacts+2)/(n+20) from activity""").fetchall())
    graph_source = "past"
    if seeds is not None:
        db.execute("create or replace temp table seeds as select unnest(?::bigint[]) item_id",
                   [sorted(seeds)])
        db.execute("""create or replace temp table graph_events as select * from past
            semi join (select distinct user_id from past semi join seeds using(item_id))
            using(user_id)""")
        graph_source = "graph_events"
    pairs = db.execute(f"""with ordered as (
        select *, list(item_id) over w as previous_items, list(t) over w as previous_times
        from {graph_source} window w as (partition by user_id,microcat_id,region_id
            order by t,item_id,e rows between 5 preceding and 1 preceding)
    ), expanded as (
        select user_id, item_id b, e, t, unnest(previous_items) a,
            unnest(previous_times) pt from ordered
    ), votes as (
        select user_id,a,b,max(case e when 'first_text_message' then 8
            when 'favorite' then 3 else 1 end) wt from expanded
        where a<>b and t>pt and t-pt<={3*HOUR} group by user_id,a,b
    ), edges as (select a,b,wt from votes union all select b,a,1 from votes),
    counts as (select a,b,sum(wt) w from edges group by a,b)
    select a,b,w from counts qualify row_number() over
        (partition by a order by w desc,b)<=250""").fetchall()
    neighbors = defaultdict(dict)
    for a,b,w in pairs:
        neighbors[a][b] = w
    seed_filter = "semi join seeds using(item_id)" if seeds is not None else ""
    cross = db.execute(f"""with messages as (
        select user_id,item_id as dest,microcat_id,region_id,min(t) as contact_time
        from past where e='first_text_message' group by all
    ), sources as (
        select p.* from past p {seed_filter} where e in ('view','favorite')
    ), votes as (
        select s.item_id as src,m.dest,s.user_id,
            max(case when m.contact_time-s.t < {3*HOUR} then 2 else 1 end) as vote
        from sources s join messages m using(user_id,microcat_id,region_id)
        where s.item_id<>m.dest and s.t<m.contact_time and s.t>=m.contact_time-{3*DAY}
        group by s.item_id,m.dest,s.user_id
    ), totals as (
        select src,dest,sum(vote) as weight from votes group by src,dest
    ) select src,dest,weight from totals qualify row_number() over
        (partition by src order by weight desc,dest)<=250""").fetchall()
    contact_graph = defaultdict(dict)
    for src,dest,weight in cross:
        contact_graph[src][dest] = weight
    return popularity, neighbors, contact_graph


def recommend(user, anchor, time, contacted, rows, meta, popular, local, popularity, neighbors, contact_graph, experiment=False, model=None, collect=False):
    if anchor not in meta:
        return [], []
    segment, location = meta[anchor]
    seen = {}
    views = defaultdict(int)
    favorites = set()
    last = {}
    banned = contacted | {anchor}
    for t,item,event in rows.get((user,segment), ()):
        if t >= time:
            break
        if event == "first_text_message":
            banned.add(item)
        else:
            views[item] += 1
            last[item] = t
            if event == "favorite":
                favorites.add(item)
            signal = (3 if event == "favorite" else 1) * 2**(-(time-t)/(2*DAY))
            seen[item] = max(seen.get(item,0),signal) + 0.12*min(seen.get(item,0),signal)
    scores = {}
    def add(item, value):
        if item not in banned:
            scores[item] = scores.get(item,0) + value

    for item, signal in seen.items():
        add(item, 6*math.log1p(2*signal))
    for item, weight in neighbors.get(anchor, {}).items():
        add(item, 1.5*math.log1p(weight))
    seeds = sorted(seen,key=lambda i:(-seen[i],i))[:16]
    for seed in seeds:
        for item,weight in neighbors.get(seed,{}).items():
            add(item, 0.45*min(1,seen[seed])*math.log1p(weight))
    for pool, boost in ((popular[segment], 0), (local[segment,location], 0.35)):
        count = 0
        for item in pool:
            if item not in banned:
                add(item, boost + 0.8/(1+count/15))
                count += 1
                if count == 100:
                    break
    contact_scores = defaultdict(float)
    for seed, influence in [(anchor,1.0)] + [(i,0.4*min(1,seen[i])) for i in seeds if i != anchor]:
        for item, weight in contact_graph.get(seed,{}).items():
            if item not in banned:
                contact_scores[item] += influence*math.log1p(weight)

    def retrieve(strength):
        combined = scores.copy()
        if strength:
            for i, value in contact_scores.items():
                combined[i] = combined.get(i,0) + strength*value
        candidates = sorted(combined,key=lambda i:(-combined[i],i))[:100]
        def rank(i):
            return combined[i] + 0.25*math.log1p(popularity.get(i,0)) + 0.55*(meta[i][1]==location)
        top = sorted(candidates,key=lambda i:(-rank(i),i))[:10]
        return candidates,top

    if experiment:
        return {name:retrieve(w) for name,w in (("baseline",0),("contact",1),("contact2",2))}
    pool,top = retrieve(CONTACT_WEIGHT)
    if not (collect or model is not None) or not pool:
        return pool,top
    anchor_edges = neighbors.get(anchor,{})
    anchor_max = max(anchor_edges.values(),default=1)
    history_size = math.log1p(len(seen))
    features = []
    for pos,i in enumerate(pool):
        interest = math.log1p(seen.get(i,0))
        popularity_score = math.log1p(popularity.get(i,0))
        proximity = math.log1p(anchor_edges.get(i,0))
        contact = math.log1p(contact_scores.get(i,0))
        local_match = int(meta[i][1]==location)
        recent = math.exp(-(time-last[i])/DAY) if i in last else 0
        features.append((math.log1p(scores.get(i,0)),interest,math.log1p(views.get(i,0)),
                         int(i in favorites),recent,proximity,anchor_edges.get(i,0)/anchor_max,
                         contact,popularity_score,local_match,1/math.sqrt(1+pos),
                         interest*local_match,proximity*local_match,interest*history_size,
                         popularity_score*local_match,int(i in last),int(i in anchor_edges)))
    x = np.asarray(features,dtype=float)
    if collect:
        return pool,x
    learned = model.predict(x, num_threads=1) if hasattr(model,"predict") else x @ model
    order = np.argsort(-learned,kind="stable")[:10]
    return pool,[pool[j] for j in order]


def run_shard(db, folder, shard, test_start, cutoff, predictions, stats, diagnose=False, samples=None, model=None):
    def path(table):
        return f"{folder}/{table}/shard={shard}/*.parquet"
    db.execute(f"""create or replace temp table events as select distinct
        user_id,item_id,t,e,microcat_id,region_id from '{path("events")}'""")
    cat = pl.read_parquet(path("cat")).select("item_id","microcat_id","region_id","location_id")
    meta = {i:((m,r),l) for i,m,r,l in cat.iter_rows()}
    queries = pl.read_parquet(path("queries")).select(
        "request_id","user_id","anchor_item_id","anchor_view_offset_us").rows()
    sample_mod = 2 if samples is not None else 8
    validation = db.execute(f"""select user_id,item_id,t from events where e='view'
        and t between ? and ? and hash(user_id)%{sample_mod}=0 qualify row_number() over
        (partition by user_id,microcat_id,region_id order by t desc,item_id)=1""",
        [cutoff-6*HOUR,cutoff]).fetchall()
    targets = defaultdict(set)
    for u,i in db.execute(f"""select user_id,item_id from events
        where e='first_text_message' and hash(user_id)%{sample_mod}=0 group by user_id,item_id
        having min(t)>? and min(t)<=?""",[cutoff,cutoff+DAY]).fetchall():
        targets[u,meta[i][0]].add(i)
    for validating in ((True,) if diagnose else (True,False)):
        batch = [(None,*v) for v in validation] if validating else queries
        start = cutoff-6*HOUR if validating else test_start
        seeds = None
        if validating:
            if not diagnose:
                stats["anchors"] += len(batch)
            batch = [q for q in batch if targets[q[1],meta[q[2]][0]] - {q[2]}]
            seeds = {q[2] for q in batch}
            users = sorted({q[1] for q in batch})
            seeds.update(i for i, in db.execute("""select distinct item_id from events
                where user_id in (select unnest(?::bigint[])) and t<=?""",
                [users,cutoff]).fetchall())
        popularity,neighbors,contact_graph = build_index(db,start,seeds)
        popular,local = defaultdict(list),defaultdict(list)
        for i in sorted(meta,key=lambda i:(-popularity.get(i,0),i)):
            segment,loc = meta[i]
            popular[segment].append(i)
            local[segment,loc].append(i)
        rows = defaultdict(list)
        users = {u for _,u,_,_ in batch}
        db.execute("create or replace temp table wanted as select unnest(?::bigint[]) user_id",
                   [sorted(users)])
        contacts = defaultdict(set)
        contact_window = "and t <= ?" if validating else ""
        for u,i in db.execute(f"""select distinct user_id,item_id from events
            semi join wanted using(user_id) where e='first_text_message' {contact_window}""",
            [cutoff] if validating else []).fetchall():
            contacts[u,meta[i][0]].add(i)
        for u,i,t,e in db.execute("""select user_id,item_id,t,e from events semi join
            wanted using(user_id) where t<=? order by t,item_id,e""",
            [max((q[3] for q in batch),default=start)]).fetchall():
            rows[u,meta[i][0]].append((t,i,e))
        for key,u,a,t in batch:
            if validating:
                if diagnose:
                    stats["anchors"] += 1
                truth = targets[u,meta[a][0]] - {a}
                if not truth:
                    continue
            result = recommend(u,a,t,contacts[u,meta[a][0]],rows,meta,popular,local,popularity,neighbors,contact_graph,diagnose and model is None and samples is None,model,samples is not None)
            if samples is not None:
                pool,features = result
                labels = np.asarray([i in truth for i in pool])
                if labels.any():
                    samples.append((features,labels))
                continue
            if diagnose and model is None:
                discount = [1/math.log2(j+2) for j in range(10)]
                denom = sum(discount[:len(truth)])
                for name,(pool,ranking) in result.items():
                    stats[name+"_ndcg"] += sum(d for d,i in zip(discount,ranking) if i in truth)/denom
                    stats[name+"_recall"] += len(truth.intersection(pool))/len(truth)
                stats["positive"] += 1
                continue
            candidates,top = result
            if validating:
                discount = [1/math.log2(j+2) for j in range(10)]
                stats["oracle"] += sum(discount[:len(truth.intersection(candidates))])/sum(discount[:len(truth)])
                stats["positive"] += 1
                stats["ndcg"] += sum(d for d,i in zip(discount,top) if i in truth)/sum(discount[:len(truth)])
                stats["recall"] += len(truth.intersection(candidates))/len(truth)
            else:
                predictions[key] = " ".join(map(str,top))


def fit_weights(samples):
    n = len(samples)
    x = np.zeros((n,100,samples[0][0].shape[1]))
    y = np.zeros((n,100))
    mask = np.zeros((n,100),dtype=bool)
    for j,(features,labels) in enumerate(samples):
        size = len(labels)
        x[j,:size] = features
        mask[j,:size] = True
        y[j,:size] = labels/labels.sum()
    weights = np.zeros(x.shape[-1])
    first = np.zeros_like(weights)
    second = np.zeros_like(weights)
    for step in range(1,201):
        logits = np.where(mask,x @ weights,-1e10)
        probs = np.exp(logits-logits.max(axis=1,keepdims=True))
        probs /= probs.sum(axis=1,keepdims=True)
        gradient = np.einsum("ij,ijk->k",probs-y,x)/n + 0.005*weights
        first = 0.9*first + 0.1*gradient
        second = 0.999*second + 0.001*gradient**2
        weights -= 0.04*(first/(1-0.9**step))/(np.sqrt(second/(1-0.999**step))+1e-8)
    Path("weights.json").write_text(json.dumps(weights.tolist(),indent=2))
    print("Training queries with retrieved positives:",n,flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--diagnose', action='store_true')
    parser.add_argument('--days-back', type=int, default=0)
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--learned', action='store_true')
    parser.add_argument('--trees', action='store_true')
    args = parser.parse_args()
    samples = [] if args.fit else None
    if args.fit:
        args.diagnose = True
        if args.days_back < 3:
            parser.error("training must precede both evaluation windows")
    model = np.asarray(json.loads(Path("weights.json").read_text())) if args.learned else None
    if args.days_back < 0 or (args.days_back and not args.diagnose):
        parser.error("--days-back requires --diagnose and a non-negative offset")
    if args.trees:
        import lightgbm as lgb
        if not args.fit:
            model = lgb.Booster(model_file="ranker.txt")
    predictions = {}
    stats = defaultdict(float)
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        folder = Path(tmp).as_posix()
        db = duckdb.connect()
        db.execute("set threads=4")
        db.execute("set memory_limit='4GB'")
        db.execute(f"set temp_directory='{folder}/spill'")
        db.execute("set enable_progress_bar=false")
        try:
            start,cutoff = prepare(db,folder)
            cutoff -= args.days_back*DAY
            for shard in range(32):
                run_shard(db,folder,shard,start,cutoff,predictions,stats,args.diagnose,samples,model)
                print(f"Partition {shard+1}/32",flush=True)
        finally:
            db.close()
    if args.fit:
        if args.trees:
            data = lgb.Dataset(np.vstack([x for x,y in samples]),
                               label=np.concatenate([y for x,y in samples]).astype(int),
                               group=[len(y) for x,y in samples])
            ranker = lgb.train(dict(objective="lambdarank",metric="ndcg",eval_at=[10],
                                    lambdarank_truncation_level=13,learning_rate=0.04,
                                    num_leaves=9,min_data_in_leaf=100,lambda_l2=5,
                                    num_threads=4,deterministic=True,force_col_wise=True,
                                    verbosity=-1),data,num_boost_round=100)
            ranker.save_model("ranker.txt")
        else:
            fit_weights(samples)
        return
    if args.diagnose:
        report = {k:v/stats["positive"] for k,v in stats.items() if k not in ("anchors","positive")}
        report["positive_queries"] = int(stats["positive"])
        Path(f"{'trees' if args.trees else 'learned' if args.learned else 'diagnostics'}_day_{args.days_back}.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(report)
        return
    report = {"cutoff_us":cutoff,"validation_anchors":int(stats["anchors"]),
              "positive_anchors":int(stats["positive"]),
              "NDCG@10":stats["ndcg"]/stats["positive"],
              "Recall@100":stats["recall"]/stats["positive"]}
    for suffix in ("","_extra"):
        ids = pl.read_parquet(DATA/f"requests{suffix}.parquet",columns=["request_id"]).to_series()
        assert ids.n_unique()==len(ids)
        output = Path(f"answer{suffix}.csv")
        short = 0
        with output.open("w",encoding="utf-8",newline="") as f:
            writer = csv.writer(f,lineterminator="\n")
            writer.writerow(["request_id","item_ids"])
            for key in ids:
                items = predictions[key]
                parts = items.split()
                assert len(set(parts))==len(parts)<=10
                short += len(parts)<10
                writer.writerow([key,items])
        report[output.name] = {"rows":len(ids),"short":short,"bytes":output.stat().st_size,
            "sha256":hashlib.sha256(output.read_bytes()).hexdigest()}
    Path("metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
