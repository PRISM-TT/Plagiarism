PROMPT = "Analyze king safety and forcing moves. Return one legal move as JSON."


def rank_candidates(moves, scores):
    chosen = []
    for move in moves:
        if scores.get(move, 0) > 0:
            chosen.append((scores[move], move))
    return sorted(chosen, reverse=True)
