import pandas as pd
import numpy as np
import re
import os
import ssl
import nltk
import torch
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# --- STEP 1: MAC SSL & NLTK SETUP ---
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

print("Updating NLTK resources...")
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

class SpotifyLyricSearch:
    def __init__(self, csv_file, sample_size=5000):
        self.csv_file = csv_file
        self.stop_words = set(stopwords.words('english'))
        
        # These are the text-based parameters from your 15-column dataset
        self.meta_cols = ['song_title', 'artist', 'album', 'genre', 'label', 'composer', 'producer']
        
        print(f"Loading {csv_file}...")
        if not os.path.exists(csv_file):
            raise FileNotFoundError(f"Could not find {csv_file} in the directory.")
            
        full_df = pd.read_csv(csv_file)
        
        # Sample data to ensure it runs quickly on MacBook Air
        self.df = full_df.sample(n=min(sample_size, len(full_df)), random_state=42).reset_index(drop=True)
        
        print("Loading PyTorch NLP Model...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.embeddings = None

    def preprocess(self, text):
        """
        Requirement: Tokenization and Stop-word removal
        """
        text = re.sub(r'[^\w\s]', '', str(text).lower())
        tokens = word_tokenize(text)
        return " ".join([w for w in tokens if w not in self.stop_words])

    def build_index(self):
        """
        Combines metadata parameters into a searchable snippet.
        """
        print("Creating searchable metadata index...")
        # Combine the relevant columns into one string for each song
        self.df['search_text'] = self.df[self.meta_cols].fillna('').agg(' '.join, axis=1)
        
        # Preprocess the combined strings
        processed_metadata = self.df['search_text'].apply(self.preprocess).tolist()
        
        print("Generating Neural Embeddings (PyTorch)...")
        # FIX: Passing processed_metadata as the first positional argument
        self.embeddings = self.model.encode(
            processed_metadata, 
            show_progress_bar=True, 
            convert_to_tensor=True
        )
        print("Index ready.")

    def predict(self, query):
        """
        Requirement: Similarity model to identify Song and Artist
        """
        cleaned_query = self.preprocess(query)
        query_embedding = self.model.encode([cleaned_query], convert_to_tensor=True)
        
        # Compute Cosine Similarity between query and database
        similarities = cosine_similarity(
            query_embedding.cpu().numpy(), 
            self.embeddings.cpu().numpy()
        ).flatten()
        
        best_idx = similarities.argmax()
        
        return {
            "song": self.df.iloc[best_idx]['song_title'],
            "artist": self.df.iloc[best_idx]['artist'],
            "score": similarities[best_idx]
        }

# --- RUN ---
if __name__ == "__main__":
    # Ensure your filename matches exactly: spotify_millsongdata.csv or spotify_songs_dataset.csv
    CSV_FILENAME = "spotify_songs_dataset.csv" 
    
    try:
        engine = SpotifyLyricSearch(CSV_FILENAME)
        engine.build_index()
        
        print("\n" + "="*50)
        # Search using ANY snippet of information (Title, Producer, Artist, etc.)
        test_query = "A pop song produced by Max Martin" 
        print(f"Searching for: '{test_query}'")
        
        result = engine.predict(test_query)
        print(f"Prediction: {result['song']} by {result['artist']}")
        print(f"Confidence: {result['score']:.4f}")
        print("="*50)
        
    except Exception as e:
        print(f"An error occurred: {e}")