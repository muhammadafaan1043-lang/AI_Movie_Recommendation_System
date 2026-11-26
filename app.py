import streamlit as st
import pandas as pd
import os
import certifi

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

import os, zipfile, urllib.request, json, ast
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Movie Recommender", page_icon="🎬", layout="wide")
DATA_DIR="data"
ML_ZIP=os.path.join(DATA_DIR,"ml-latest-small.zip")
ML_DIR=os.path.join(DATA_DIR,"ml-latest-small")
TMDB_MOVIES=os.path.join(DATA_DIR,"tmdb_5000_movies.csv")
TMDB_CREDITS=os.path.join(DATA_DIR,"tmdb_5000_credits.csv")

@st.cache_data
def ensure_movielens():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(ML_ZIP):
        url="https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
        st.info("Downloading MovieLens ratings dataset (one time)...")
        urllib.request.urlretrieve(url,ML_ZIP)
    if not os.path.exists(os.path.join(ML_DIR,"movies.csv")):
        with zipfile.ZipFile(ML_ZIP,"r") as z:
            z.extractall(DATA_DIR)
    return ML_DIR

def parse_json_col(value, key="name"):
    try:
        arr=json.loads(value) if isinstance(value,str) else []
        return " ".join(str(x.get(key,"")) for x in arr if isinstance(x,dict))
    except Exception:
        return ""

def parse_genres(value):
    try:
        arr=json.loads(value) if isinstance(value,str) else []
        return [x.get("name","") for x in arr if isinstance(x,dict)]
    except:
        return []

@st.cache_data
def prepare_data():
    ml_dir=ensure_movielens()
    ml_movies=pd.read_csv(os.path.join(ml_dir,"movies.csv"))
    ratings=pd.read_csv(os.path.join(ml_dir,"ratings.csv"))
    links=pd.read_csv(os.path.join(ml_dir,"links.csv"))
    ratings_stats=ratings.groupby("movieId").agg(avg_rating=("rating","mean"),rating_count=("rating","count")).reset_index()
    ml_movies=ml_movies.merge(ratings_stats,on="movieId",how="left").merge(links,on="movieId",how="left")
    ml_movies["avg_rating"]=ml_movies["avg_rating"].fillna(0)
    ml_movies["rating_count"]=ml_movies["rating_count"].fillna(0)
    ml_movies["tmdbId"]=pd.to_numeric(ml_movies["tmdbId"],errors="coerce")

    if not os.path.exists(TMDB_MOVIES):
        return ml_movies, ratings, None, "TMDB metadata files are missing."
    tmdb=pd.read_csv(TMDB_MOVIES)
    credits=None
    if os.path.exists(TMDB_CREDITS):
        credits=pd.read_csv(TMDB_CREDITS)
    tmdb["tmdbId"]=pd.to_numeric(tmdb["id"],errors="coerce")
    tmdb["genres_list"]=tmdb["genres"].apply(parse_genres)
    tmdb["genre_text"]=tmdb["genres_list"].apply(lambda x:" ".join(x))
    tmdb["keywords_text"]=tmdb["keywords"].apply(lambda x:parse_json_col(x))
    tmdb["overview"]=tmdb["overview"].fillna("")
    tmdb["title"]=tmdb["title"].fillna(tmdb["original_title"])
    tmdb["release_year"]=pd.to_datetime(tmdb["release_date"],errors="coerce").dt.year
    tmdb["vote_average"]=pd.to_numeric(tmdb["vote_average"],errors="coerce").fillna(0)
    tmdb["popularity"]=pd.to_numeric(tmdb["popularity"],errors="coerce").fillna(0)
    if credits is not None:
        credits["tmdbId"]=pd.to_numeric(credits["movie_id"],errors="coerce")
        credits["cast_names"]=credits["cast"].apply(lambda x:parse_json_col(x))
        credits["crew_names"]=credits["crew"].apply(lambda x:parse_json_col(x))
        tmdb=tmdb.merge(credits[["tmdbId","cast_names","crew_names"]],on="tmdbId",how="left")
    else:
        tmdb["cast_names"]="";tmdb["crew_names"]=""
    joined=ml_movies.merge(tmdb,on="tmdbId",how="inner",suffixes=("_ml","_tmdb"))
    joined["title_display"]=joined["title_tmdb"].fillna(joined["title_ml"])
    joined["genres_display"]=joined["genre_text"].fillna(joined["genres_ml"].fillna(""))
    joined["text_features"]=(joined["genres_display"].fillna("")+" "+joined["overview"].fillna("")+" "+
        joined["keywords_text"].fillna("")+" "+joined["cast_names"].fillna("")+" "+joined["crew_names"].fillna(""))
    return joined, ratings, tmdb, None

st.title("🎬 AI Movie Recommendation System")
st.markdown("**Two datasets:** TMDB 5000 metadata + MovieLens Latest Small ratings. Select your preferences to receive ranked movie suggestions.")
try:
    catalog, ratings, tmdb, err=prepare_data()
except Exception as e:
    st.error("Could not load datasets. Check internet connection and dataset files. Details: "+str(e))
    st.stop()
if err:
    st.warning(err)
    st.markdown("Place TMDB files into the `data` folder as described in README, then rerun.")
    st.stop()

# Merge ratings count/average into catalog, some ids may not be linked
catalog=catalog.drop_duplicates("movieId").copy()
catalog["avg_rating"]=catalog["avg_rating"].fillna(catalog["vote_average"]/2)
catalog["rating_count"]=catalog["rating_count"].fillna(0)
catalog["genres_list"]=catalog["genres_display"].apply(lambda x:[g.strip() for g in str(x).split("|") if g.strip()] if "|" in str(x) else parse_genres(x) if str(x).startswith("[") else [g.strip() for g in str(x).split() if g.strip()])
if "release_year" not in catalog.columns:
    catalog["release_year"] = 0

if "year" in catalog.columns:
    catalog["release_year"] = catalog["release_year"].fillna(catalog["year"])

if "release_date" in catalog.columns:
    dates = pd.to_datetime(catalog["release_date"], errors="coerce")
    catalog["release_year"] = catalog["release_year"].fillna(dates.dt.year)

catalog["release_year"] = catalog["release_year"].fillna(0)
catalog["overview"]=catalog["overview"].fillna("No synopsis available.")
@st.cache_data
def vectorize(texts):
    vec=TfidfVectorizer(stop_words="english",max_features=20000)
    matrix=vec.fit_transform(texts)
    return matrix
features=catalog["text_features"].fillna("").astype(str)
tfidf=vectorize(features.tolist())
similarity=cosine_similarity(tfidf)

genres=sorted(set(g for items in catalog["genres_list"] for g in items if g))
with st.sidebar:
    st.header("Choose your preferences")
    chosen_genres=st.multiselect("Genres",genres)
    favorite=st.selectbox("Favorite movie (optional)",["None"]+catalog["title_display"].dropna().astype(str).tolist())
    min_rating=st.slider("Minimum average rating (MovieLens 0–5)",0.0,5.0,3.0,0.5)
    min_votes=st.slider("Minimum number of ratings",0,1000,0,50)
    year_lo=int(max(1900,catalog["release_year"].min()))
    year_hi=int(catalog["release_year"].max())
    years=st.slider("Release years",year_lo,year_hi,(year_lo,year_hi))
    result_n=st.slider("Number of recommendations",5,20,10)
    include_unrated=st.checkbox("Include movies without MovieLens ratings",True)
    run=st.button("✨ Get Recommendations",use_container_width=True)

if run:
    eligible=catalog.copy()
    if chosen_genres:
        eligible=eligible[eligible["genres_list"].apply(lambda gs:any(g in gs for g in chosen_genres))]
    eligible=eligible[eligible["release_year"].between(years[0],years[1])]
    if include_unrated:
        eligible=eligible[(eligible["avg_rating"]>=min_rating)|(eligible["rating_count"]==0)]
    else:
        eligible=eligible[(eligible["avg_rating"]>=min_rating)&(eligible["rating_count"]>=min_votes)]
    if favorite!="None":
        favrow=catalog[catalog["title_display"]==favorite]
        favindex=favrow.index[0]
        scores=similarity[favindex,eligible.index.to_numpy()]
    else:
        scores=np.zeros(len(eligible))
        if chosen_genres:
            scores=np.array([sum(g in gs for g in chosen_genres)/len(chosen_genres) for gs in eligible["genres_list"]])
    rating_norm=eligible["avg_rating"].to_numpy()/5.0
    popularity_norm=np.log1p(eligible["rating_count"].to_numpy())
    if popularity_norm.max()>0: popularity_norm=popularity_norm/popularity_norm.max()
    final_score=0.60*scores+0.25*rating_norm+0.15*popularity_norm
    ranked=eligible.copy()
    ranked["recommendation_score"]=final_score
    if favorite!="None": ranked=ranked[ranked["title_display"]!=favorite]
    ranked=ranked.sort_values("recommendation_score",ascending=False).head(result_n)
    st.subheader("Your recommendations")
    if ranked.empty:
        st.warning("No matches for these choices. Broaden the year range, reduce rating threshold, or select fewer genres.")
    else:
        st.caption("Ranking blends content similarity (60%), average rating (25%), and rating-count popularity (15%).")
        cols=st.columns(3)
        for idx,(_,r) in enumerate(ranked.iterrows()):
            with cols[idx%3]:
                st.markdown("### 🎞️ "+str(r["title_display"]))
                year=int(r["release_year"]) if r["release_year"] else "Unknown"
                st.caption(f"{year} · ⭐ {r['avg_rating']:.2f}/5 · {int(r['rating_count'])} ratings")
                st.write(r["overview"])
                st.write("**Genres:** "+", ".join(r["genres_list"]))
                st.progress(min(1.0,max(0.0,float(r["recommendation_score"]))))
                st.caption("Recommendation score: "+str(round(float(r["recommendation_score"])*100))+"%")
else:
    st.info("Select options in the sidebar and press **Get Recommendations**.")
    st.metric("Movie catalog size",f"{len(catalog):,}")
    st.metric("MovieLens ratings loaded",f"{len(ratings):,}")
    st.write("The app uses TF-IDF and cosine similarity on metadata and MovieLens ratings to rank movie suggestions.")
