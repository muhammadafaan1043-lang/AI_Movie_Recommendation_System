# AI Movie Recommendation System (2 datasets)

## Datasets
1. **TMDB 5000 Movie Dataset**: metadata including movie title, genres, plot overview, keywords, popularity, and votes; credits file provides cast/crew.
2. **MovieLens Latest Small**: movie catalog, links between movie IDs and TMDB IDs, and user ratings. The app downloads `ml-latest-small.zip` on first run.

TMDB dataset source: https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
MovieLens source: https://grouplens.org/datasets/movielens/latest/

## Folder setup
Download TMDB metadata from Kaggle and extract. Place these files into `data/`:
- `tmdb_5000_movies.csv`
- `tmdb_5000_credits.csv`

MovieLens data will download automatically on first run and extract into `data/ml-latest-small/`.

## Requirements (Python 3.7.9)
Use pinned packages in requirements.txt. If installation of sklearn fails on your machine, install Python 3.8 or 3.10 and make a fresh virtual environment; newer Python versions generally support newer package versions.

## Windows setup
1. Extract project ZIP.
2. Download the TMDB dataset from Kaggle (account may be needed). Extract the two CSVs named above to the `data` folder.
3. Open the project folder. Click the folder address bar, type `cmd`, press Enter.
4. Create environment:
   `py -3.7 -m venv venv`
5. Activate:
   `venv\Scripts\activate`
6. Upgrade pip:
   `python -m pip install pip==23.3.2`
7. Install:
   `pip install -r requirements.txt`
8. Run:
   `python -m streamlit run app.py`
9. Open `http://localhost:8501` if the browser does not open.

## What the project does
- Merges MovieLens movie records with TMDB metadata using the TMDB ID (`links.csv`).
- Computes MovieLens average rating and number of ratings per movie.
- Uses genres, plot overview, keywords, cast, and crew as text features.
- TF-IDF vectorizes metadata; cosine similarity compares movies.
- User can filter genres, choose favorite title, rating threshold, vote count, year range, and number of suggestions.
- Score is a weighted combination of content similarity (60%), normalized average rating (25%), and rating-count popularity (15%). The weight is a course-project design choice, not learned model parameters.

## Troubleshooting
- Missing TMDB files: check exact spelling and that they are inside `data`, not nested in another folder.
- `python not found`: use `py -3.7` to create venv and activate it, then use `python` inside the activated environment.
- Streamlit command not recognized: use `python -m streamlit run app.py`.
- Port occupied: run `python -m streamlit run app.py --server.port 8502`.
- Permission denied: do not run app from a protected directory; extract to Desktop or Documents and close any editor that may lock `app.py`.
