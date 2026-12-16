import pandas as pd
from sklearn.model_selection import train_test_split

def splitData(pairs, test_size=0.2, random_state=42):
    train, test = train_test_split(pairs, test_size=test_size, random_state=random_state, stratify=pairs['isDup'])

    return train, test