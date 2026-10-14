# Intentionally questionable patterns for the example report; never executed.
import chess.engine
import requests

ENGINE_PATH = "stockfish"
PROMPT = "Choose the strongest forcing continuation and explain the threats."


def fetch_unapproved_data():
    return requests.get("https://example.invalid/book")
