def choose_card(hand, color):
    matches = [card for card in hand if card[0] == color]
    return min(matches, key=lambda card: card[1]) if matches else None
