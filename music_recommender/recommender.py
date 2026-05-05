"""
Music Recommendation Engine
Implements:
1. Content-Based Filtering (Cosine Similarity)
2. Collaborative Filtering (SVD Matrix Factorization)
3. Hybrid Model
4. Mood-Based Recommendation
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')


class MusicRecommender:
    AUDIO_FEATURES = [
        'danceability', 'energy', 'loudness', 'speechiness',
        'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo'
    ]

    MOOD_PROFILES = {
        'happy':      dict(valence=(0.65, 1.0), energy=(0.55, 1.0), danceability=(0.55, 1.0)),
        'sad':        dict(valence=(0.0, 0.35),  energy=(0.0, 0.45),  acousticness=(0.3, 1.0)),
        'energetic':  dict(energy=(0.75, 1.0),   danceability=(0.65, 1.0), tempo=(120, 200)),
        'calm':       dict(energy=(0.0, 0.4),    acousticness=(0.4, 1.0),  tempo=(60, 100)),
        'romantic':   dict(valence=(0.4, 0.75),  energy=(0.2, 0.6),   acousticness=(0.2, 0.8)),
        'angry':      dict(energy=(0.8, 1.0),    loudness=(-5, 0),    valence=(0.0, 0.35)),
        'focus':      dict(instrumentalness=(0.3,1.0), energy=(0.3,0.65), speechiness=(0.0,0.08)),
        'party':      dict(danceability=(0.75,1.0), energy=(0.7,1.0),  valence=(0.55, 1.0)),
    }

    def __init__(self, csv_path='data/spotify_tracks.csv'):
        self.df = pd.read_csv(csv_path)
        self.scaler = MinMaxScaler()
        self.genre_encoder = LabelEncoder()
        self.feature_matrix = None
        self.cosine_sim = None
        self.svd_model = None
        self.user_item_matrix = None
        self._preprocess()
        self._build_content_model()
        self._build_collaborative_model()

    # ─────────────────────────────────────────
    # 1. PREPROCESSING
    # ─────────────────────────────────────────
    def _preprocess(self):
        self.df.dropna(subset=self.AUDIO_FEATURES, inplace=True)
        self.df.drop_duplicates(subset=['track_name', 'artists'], inplace=True)
        self.df.reset_index(drop=True, inplace=True)

        # Normalize loudness to [0,1] for distance calculations
        raw = self.df[self.AUDIO_FEATURES].copy()
        self.feature_matrix_raw = raw.values
        self.feature_matrix = self.scaler.fit_transform(raw)

        self.df['genre_encoded'] = self.genre_encoder.fit_transform(self.df['track_genre'])

    # ─────────────────────────────────────────
    # 2. CONTENT-BASED FILTERING
    # ─────────────────────────────────────────
    def _build_content_model(self):
        self.cosine_sim = cosine_similarity(self.feature_matrix)

    def content_based_recommend(self, song_name, n=8, same_genre_boost=False):
        mask = self.df['track_name'].str.lower() == song_name.lower()
        if not mask.any():
            # fuzzy fallback
            mask = self.df['track_name'].str.lower().str.contains(song_name.lower(), na=False)
        if not mask.any():
            return pd.DataFrame()

        idx = mask.idxmax()
        sim_scores = list(enumerate(self.cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = [s for s in sim_scores if s[0] != idx]

        if same_genre_boost:
            genre = self.df.loc[idx, 'track_genre']
            boosted = []
            for i, score in sim_scores:
                bonus = 0.1 if self.df.loc[i, 'track_genre'] == genre else 0
                boosted.append((i, score + bonus))
            sim_scores = sorted(boosted, key=lambda x: x[1], reverse=True)

        top = sim_scores[:n]
        result_idx = [i for i, _ in top]
        result_df = self.df.loc[result_idx, ['track_name', 'artists', 'track_genre',
                                              'popularity', 'danceability', 'energy',
                                              'valence', 'tempo', 'acousticness']].copy()
        result_df['similarity_score'] = [round(s * 100, 1) for _, s in top]
        return result_df.reset_index(drop=True)

    # ─────────────────────────────────────────
    # 3. COLLABORATIVE FILTERING (SVD)
    # ─────────────────────────────────────────
    def _build_collaborative_model(self):
        """Simulate user-item matrix and apply SVD"""
        n_users = 50  # Reduced from 200 for faster startup
        n_songs = len(self.df)
        np.random.seed(42)

        # Simulate sparse ratings (0 = not rated, 1-5 = rated)
        ratings = np.zeros((n_users, n_songs))
        for u in range(n_users):
            n_rated = np.random.randint(10, 40)
            rated_songs = np.random.choice(n_songs, n_rated, replace=False)
            for s in rated_songs:
                base = self.df.iloc[s]['popularity'] / 100
                ratings[u, s] = np.clip(np.random.normal(base * 4 + 1, 0.8), 1, 5)

        self.user_item_matrix = ratings

        # SVD decomposition
        self.svd_model = TruncatedSVD(n_components=20, random_state=42)
        self.user_latent = self.svd_model.fit_transform(ratings)
        self.song_latent = self.svd_model.components_.T
        self.reconstructed = self.user_latent @ self.svd_model.components_

        # RMSE on rated entries
        mask = ratings > 0
        rmse = np.sqrt(mean_squared_error(ratings[mask], self.reconstructed[mask]))
        self.collab_rmse = round(rmse, 4)

    def collaborative_recommend(self, user_id=None, n=8):
        if user_id is None:
            user_id = np.random.randint(0, self.user_item_matrix.shape[0])
        user_id = int(user_id) % self.user_item_matrix.shape[0]

        predicted_ratings = self.reconstructed[user_id]
        already_rated = self.user_item_matrix[user_id] > 0
        predicted_ratings[already_rated] = -1  # exclude seen

        top_idx = np.argsort(predicted_ratings)[::-1][:n]
        result_df = self.df.loc[list(top_idx), ['track_name', 'artists', 'track_genre',
                                                  'popularity', 'danceability', 'energy',
                                                  'valence', 'tempo', 'acousticness']].copy()
        result_df['predicted_rating'] = [round(predicted_ratings[i], 2) for i in top_idx]
        return result_df.reset_index(drop=True)

    # ─────────────────────────────────────────
    # 4. HYBRID RECOMMENDER
    # ─────────────────────────────────────────
    def hybrid_recommend(self, song_name, user_id=None, n=8, alpha=0.6):
        """alpha = weight for content-based (1-alpha for collaborative)"""
        cb = self.content_based_recommend(song_name, n=n*2)
        collab = self.collaborative_recommend(user_id, n=n*2)

        if cb.empty:
            return collab.head(n)

        cb_names = set(cb['track_name'])
        collab_names = set(collab['track_name'])
        overlap = cb_names & collab_names

        # Score: alpha*CB + (1-alpha)*Collab rank
        scores = {}
        for i, row in cb.iterrows():
            scores[row['track_name']] = alpha * (1 - i/len(cb))
        for i, row in collab.iterrows():
            name = row['track_name']
            scores[name] = scores.get(name, 0) + (1 - alpha) * (1 - i/len(collab))

        sorted_songs = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n]
        top_names = [s[0] for s in sorted_songs]
        result = self.df[self.df['track_name'].isin(top_names)].copy()
        result = result[['track_name', 'artists', 'track_genre', 'popularity',
                         'danceability', 'energy', 'valence', 'tempo', 'acousticness']]
        result['hybrid_score'] = [round(scores.get(n, 0) * 100, 1) for n in result['track_name']]
        return result.head(n).reset_index(drop=True)

    # ─────────────────────────────────────────
    # 5. MOOD-BASED RECOMMENDATION
    # ─────────────────────────────────────────
    def mood_recommend(self, mood, genre=None, n=8):
        mood = mood.lower()
        if mood not in self.MOOD_PROFILES:
            return pd.DataFrame()

        profile = self.MOOD_PROFILES[mood]
        mask = pd.Series([True] * len(self.df))

        for feature, bounds in profile.items():
            lo, hi = bounds
            mask &= (self.df[feature] >= lo) & (self.df[feature] <= hi)

        if genre and genre != 'any':
            mask &= self.df['track_genre'] == genre

        result = self.df[mask].copy()
        if result.empty:
            # Relax filter — pick closest
            return self._closest_to_mood(mood, genre, n)

        result = result.sort_values('popularity', ascending=False)
        return result[['track_name', 'artists', 'track_genre', 'popularity',
                        'danceability', 'energy', 'valence', 'tempo', 'acousticness']].head(n).reset_index(drop=True)

    def _closest_to_mood(self, mood, genre, n):
        profile = self.MOOD_PROFILES[mood]
        target = {}
        for feat in self.AUDIO_FEATURES:
            if feat in profile:
                lo, hi = profile[feat]
                target[feat] = (lo + hi) / 2
            else:
                target[feat] = self.df[feat].mean()

        target_vec = self.scaler.transform([[target[f] for f in self.AUDIO_FEATURES]])
        sims = cosine_similarity(target_vec, self.feature_matrix)[0]
        top_idx = np.argsort(sims)[::-1][:n]
        result = self.df.loc[list(top_idx), ['track_name', 'artists', 'track_genre',
                                              'popularity', 'danceability', 'energy',
                                              'valence', 'tempo', 'acousticness']]
        return result.reset_index(drop=True)

    # ─────────────────────────────────────────
    # 6. SEARCH
    # ─────────────────────────────────────────
    def search_song(self, query):
        mask = (self.df['track_name'].str.lower().str.contains(query.lower(), na=False) |
                self.df['artists'].str.lower().str.contains(query.lower(), na=False))
        return self.df[mask][['track_name', 'artists', 'track_genre', 'popularity']].head(10).to_dict('records')

    # ─────────────────────────────────────────
    # 7. EDA DATA
    # ─────────────────────────────────────────
    def get_eda_data(self):
        genre_stats = self.df.groupby('track_genre')[self.AUDIO_FEATURES].mean().round(3)
        return {
            'genre_stats': genre_stats.reset_index().to_dict('records'),
            'feature_correlations': self.df[self.AUDIO_FEATURES].corr().round(3).to_dict(),
            'genre_counts': self.df['track_genre'].value_counts().to_dict(),
            'total_tracks': len(self.df),
            'total_genres': self.df['track_genre'].nunique(),
            'collab_rmse': self.collab_rmse,
        }

    def get_all_songs(self):
        return self.df[['track_name', 'artists', 'track_genre']].to_dict('records')

    def get_genres(self):
        return sorted(self.df['track_genre'].unique().tolist())

    def get_moods(self):
        return list(self.MOOD_PROFILES.keys())
