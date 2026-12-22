import math

def sentence_score(chances):
    # chances: the chance of each word in the sentence, in order
    # return one score: a likelier sentence scores higher
    if not chances:
        return 0.0
    return sum(math.log(c) for c in chances)