# Spotify Search 

Just a quick project I put together because I got tired of not being able to find songs when I only remember a random lyric or who produced it. 

It uses a vector-based search instead of just matching text, so you can search for "that max martin pop track" and it'll actually know what you mean.

## Quick Start
1. Clone the repo.
2. `pip install -r requirements.txt`
3. Run `python search.py "your lyrics here"`

## How it works (the short version)
I'm using `sentence-transformers` to turn song metadata into vectors. When you search, it calculates the cosine similarity between your query and the database (about 50k songs). 

It’s way faster than I expected, though the first run takes a second to load the model into memory.

## To-do
- [ ] Add a proper web UI (right now it's just terminal output).
- [ ] Support for non-English lyrics.