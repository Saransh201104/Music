# 🎵 SonicMind — AI-Powered Music Recommendation System

## Setup & Run

### Step 1: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Generate dataset
```bash
python generate_dataset.py
```

### Step 3: Run the app
```bash
python app.py
```

### Step 4: Open browser
Visit: http://localhost:5000

---

## Project Structure
```
music_recommender/
├── app.py               ← Flask backend + API routes
├── recommender.py       ← All ML models
├── generate_dataset.py  ← Dataset generation
├── requirements.txt     ← Dependencies
├── data/
│   └── spotify_tracks.csv   ← Generated dataset
└── templates/
    └── index.html       ← Frontend UI
```

## ML Models Implemented
1. Content-Based Filtering (Cosine Similarity)
2. Collaborative Filtering (SVD Matrix Factorization)
3. Hybrid Model (Weighted Combination)
4. Mood-Based Filtering

## For Real Spotify Data
Download from: https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset
Replace data/spotify_tracks.csv with the downloaded file.
