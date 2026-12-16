import pandas as pd

def balance(pairs, ratio=1):
    pos = pairs[pairs['isDup'] == 1]
    neg = pairs[pairs['isDup'] == 0]

    negSamples = neg.sample(n=len(pos) * ratio, random_state=42)

    balanced = pd.concat([pos, negSamples]).sample(frac=1, random_state=42)
    balanced = balanced.reset_index(drop=True)

    return balanced