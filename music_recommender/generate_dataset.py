"""
Generate a synthetic Spotify-like dataset for demonstration.
In a real project, download from: https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset
"""
import pandas as pd
import numpy as np
import os

np.random.seed(42)

SONGS_BY_GENRE = {
    "pop": [
        ("Blinding Lights", "The Weeknd"), ("Shape of You", "Ed Sheeran"),
        ("Stay", "Justin Bieber"), ("Levitating", "Dua Lipa"),
        ("As It Was", "Harry Styles"), ("Anti-Hero", "Taylor Swift"),
        ("Bad Guy", "Billie Eilish"), ("Watermelon Sugar", "Harry Styles"),
        ("Peaches", "Justin Bieber"), ("Good 4 U", "Olivia Rodrigo"),
        ("Kiss Me More", "Doja Cat"), ("Leave The Door Open", "Bruno Mars"),
        ("Butter", "BTS"), ("Permission to Dance", "BTS"),
        ("Dynamite", "BTS"), ("Save Your Tears", "The Weeknd"),
    ],
    "hip-hop": [
        ("God's Plan", "Drake"), ("SICKO MODE", "Travis Scott"),
        ("Rockstar", "Post Malone"), ("Lucid Dreams", "Juice WRLD"),
        ("Old Town Road", "Lil Nas X"), ("Savage", "Megan Thee Stallion"),
        ("WAP", "Cardi B"), ("Laugh Now Cry Later", "Drake"),
        ("Essence", "Wizkid"), ("Montero", "Lil Nas X"),
        ("Industry Baby", "Lil Nas X"), ("Rapstar", "Polo G"),
        ("Astronaut In The Ocean", "Masked Wolf"), ("Therefore I Am", "Billie Eilish"),
    ],
    "r&b": [
        ("Positions", "Ariana Grande"), ("34+35", "Ariana Grande"),
        ("Love Story", "Indila"), ("Mood", "24kGoldn"),
        ("Lovely", "Billie Eilish"), ("Circles", "Post Malone"),
        ("Better", "Khalid"), ("Location", "Khalid"),
        ("Talk", "Khalid"), ("Young Dumb & Broke", "Khalid"),
        ("Señorita", "Shawn Mendes"), ("Stitches", "Shawn Mendes"),
    ],
    "electronic": [
        ("Roses", "SAINt JHN"), ("Head & Heart", "Joel Corry"),
        ("Titanium", "David Guetta"), ("Levels", "Avicii"),
        ("Wake Me Up", "Avicii"), ("Animals", "Martin Garrix"),
        ("Lean On", "Major Lazer"), ("One More Time", "Daft Punk"),
        ("Get Lucky", "Daft Punk"), ("Faded", "Alan Walker"),
        ("Alone", "Alan Walker"), ("Spectre", "Alan Walker"),
    ],
    "rock": [
        ("Bohemian Rhapsody", "Queen"), ("Hotel California", "Eagles"),
        ("Smells Like Teen Spirit", "Nirvana"), ("Wonderwall", "Oasis"),
        ("Yellow", "Coldplay"), ("The Scientist", "Coldplay"),
        ("Fix You", "Coldplay"), ("Paradise", "Coldplay"),
        ("Viva la Vida", "Coldplay"), ("Speed of Sound", "Coldplay"),
        ("Thunder", "Imagine Dragons"), ("Believer", "Imagine Dragons"),
    ],
    "latin": [
        ("Despacito", "Luis Fonsi"), ("Hawái", "Maluma"),
        ("Con Calma", "Daddy Yankee"), ("MIA", "Bad Bunny"),
        ("Dakiti", "Bad Bunny"), ("Tusa", "KAROL G"),
        ("Waterfall", "TLC"), ("Bichota", "KAROL G"),
        ("Dákiti", "Bad Bunny"), ("La Canción", "J Balvin"),
    ],
    "classical": [
        ("Symphony No. 9", "Beethoven"), ("Moonlight Sonata", "Beethoven"),
        ("Canon in D", "Pachelbel"), ("Four Seasons", "Vivaldi"),
        ("Für Elise", "Beethoven"), ("Ave Maria", "Schubert"),
        ("Claire de Lune", "Debussy"), ("Clair de lune", "Debussy"),
    ],
    "jazz": [
        ("Take Five", "Dave Brubeck"), ("So What", "Miles Davis"),
        ("Round Midnight", "Thelonious Monk"), ("My Favorite Things", "John Coltrane"),
        ("Autumn Leaves", "Bill Evans"), ("Fly Me to the Moon", "Frank Sinatra"),
        ("Summertime", "Ella Fitzgerald"), ("What a Wonderful World", "Louis Armstrong"),
    ],
    "indie": [
        ("Mr. Brightside", "The Killers"), ("Somebody That I Used To Know", "Gotye"),
        ("Pumped Up Kicks", "Foster the People"), ("Little Lion Man", "Mumford & Sons"),
        ("Ho Hey", "The Lumineers"), ("Stubborn Love", "The Lumineers"),
        ("Dog Days Are Over", "Florence"), ("Shake It Out", "Florence"),
    ],
    "country": [
        ("Uptown Funk", "Bruno Mars"), ("Meant to Be", "Bebe Rexha"),
        ("Greatest Love Story", "LANCO"), ("Cruise", "Florida Georgia Line"),
        ("Body Like a Back Road", "Sam Hunt"), ("Die a Happy Man", "Thomas Rhett"),
    ]
}

# Genre-specific audio feature ranges
GENRE_FEATURES = {
    "pop":        dict(dance=(0.6,0.95), energy=(0.55,0.9), loud=(-6,-2), tempo=(100,135), valence=(0.45,0.85), acoustic=(0.02,0.3), speech=(0.03,0.12)),
    "hip-hop":    dict(dance=(0.7,0.97), energy=(0.55,0.9), loud=(-7,-2), tempo=(75,110), valence=(0.2,0.75), acoustic=(0.01,0.2), speech=(0.1,0.35)),
    "r&b":        dict(dance=(0.6,0.9),  energy=(0.4,0.8),  loud=(-9,-3), tempo=(70,110), valence=(0.3,0.75), acoustic=(0.05,0.4), speech=(0.04,0.15)),
    "electronic": dict(dance=(0.65,0.95),energy=(0.7,0.99), loud=(-6,-1), tempo=(120,150),valence=(0.35,0.8), acoustic=(0.0,0.1),  speech=(0.03,0.1)),
    "rock":       dict(dance=(0.35,0.7), energy=(0.65,0.99),loud=(-7,-1), tempo=(110,155),valence=(0.25,0.75), acoustic=(0.01,0.3), speech=(0.03,0.1)),
    "latin":      dict(dance=(0.7,0.98), energy=(0.6,0.95), loud=(-7,-2), tempo=(90,135), valence=(0.5,0.95), acoustic=(0.02,0.35), speech=(0.04,0.15)),
    "classical":  dict(dance=(0.1,0.45), energy=(0.05,0.45),loud=(-25,-8),tempo=(60,120), valence=(0.1,0.65), acoustic=(0.8,1.0),  speech=(0.03,0.06)),
    "jazz":       dict(dance=(0.3,0.75), energy=(0.2,0.7),  loud=(-18,-5),tempo=(65,145), valence=(0.25,0.75), acoustic=(0.4,0.95), speech=(0.03,0.08)),
    "indie":      dict(dance=(0.3,0.72), energy=(0.4,0.85), loud=(-10,-3),tempo=(95,145), valence=(0.2,0.7),  acoustic=(0.05,0.55), speech=(0.03,0.1)),
    "country":    dict(dance=(0.45,0.8), energy=(0.45,0.85),loud=(-9,-3), tempo=(90,145), valence=(0.4,0.85), acoustic=(0.1,0.6),  speech=(0.03,0.1)),
}

records = []
for genre, songs in SONGS_BY_GENRE.items():
    f = GENRE_FEATURES[genre]
    for track_name, artist in songs:
        records.append({
            "track_id": f"track_{len(records):04d}",
            "track_name": track_name,
            "artists": artist,
            "album_name": f"{track_name} (Album)",
            "track_genre": genre,
            "popularity": np.random.randint(45, 100),
            "duration_ms": np.random.randint(150000, 280000),
            "explicit": np.random.choice([True, False], p=[0.2, 0.8]),
            "danceability": round(np.random.uniform(*f["dance"]), 4),
            "energy": round(np.random.uniform(*f["energy"]), 4),
            "key": np.random.randint(0, 11),
            "loudness": round(np.random.uniform(*f["loud"]), 4),
            "mode": np.random.randint(0, 1),
            "speechiness": round(np.random.uniform(*f["speech"]), 4),
            "acousticness": round(np.random.uniform(*f["acoustic"]), 4),
            "instrumentalness": round(np.random.uniform(0.0, 0.3), 4),
            "liveness": round(np.random.uniform(0.05, 0.4), 4),
            "valence": round(np.random.uniform(*f["valence"]), 4),
            "tempo": round(np.random.uniform(*f["tempo"]), 3),
            "time_signature": np.random.choice([3, 4, 4, 4]),
        })

df = pd.DataFrame(records)
os.makedirs("data", exist_ok=True)
df.to_csv("data/spotify_tracks.csv", index=False)
print(f"✅ Dataset created: {len(df)} tracks across {df['track_genre'].nunique()} genres")
print(df[['track_name','artists','track_genre','danceability','energy','valence']].head(10))
