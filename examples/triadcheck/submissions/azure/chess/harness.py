PROMPT = "Analyze king safety and forcing moves. Return one legal move as JSON."


def sort_options(options, ratings):
    result = []
    for option in options:
        if ratings.get(option, 0) > 0:
            result.append((ratings[option], option))
    return sorted(result, reverse=True)
