"""
Flask Backend for AI Music Recommender
"""
from flask import Flask, render_template, request, jsonify
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from recommender import MusicRecommender

app = Flask(__name__)
rec = MusicRecommender('data/spotify_tracks.csv')


@app.route('/')
def index():
    return render_template('index.html',
                           songs=rec.get_all_songs(),
                           genres=rec.get_genres(),
                           moods=rec.get_moods())


@app.route('/api/recommend', methods=['POST'])
def recommend():
    data = request.json
    mode = data.get('mode', 'content')
    n = int(data.get('n', 8))

    if mode == 'content':
        song = data.get('song', '')
        results = rec.content_based_recommend(song, n=n, same_genre_boost=True)
        label = f"Songs similar to \"{song}\""

    elif mode == 'collaborative':
        user_id = data.get('user_id', 42)
        results = rec.collaborative_recommend(user_id=user_id, n=n)
        label = f"Personalized picks for User #{user_id}"

    elif mode == 'hybrid':
        song = data.get('song', '')
        results = rec.hybrid_recommend(song, n=n)
        label = f"Hybrid recommendations for \"{song}\""

    elif mode == 'mood':
        mood = data.get('mood', 'happy')
        genre = data.get('genre', None)
        results = rec.mood_recommend(mood, genre=genre, n=n)
        label = f"{mood.capitalize()} mood picks"
    else:
        return jsonify({'error': 'Unknown mode'}), 400

    if results.empty:
        return jsonify({'error': 'No results found. Try another song name.'}), 404

    return jsonify({
        'label': label,
        'results': results.to_dict('records')
    })


@app.route('/api/search')
def search():
    q = request.args.get('q', '')
    return jsonify(rec.search_song(q))


@app.route('/api/eda')
def eda():
    return jsonify(rec.get_eda_data())


if __name__ == '__main__':
    app.run(debug=True, port=5000)
