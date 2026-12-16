from rank_bm25 import BM25Okapi
import pandas as pd

def buildIndex(df):
    corpus = [text.split() for text in df['text']]
    bm25 = BM25Okapi(corpus)
    return bm25

def retrieveCandidates(text, bm25, df, topK=50):
    tokens = text.split()
    scores = bm25.get_scores(tokens)

    #topK indices
    topIndices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:topK]

    candidates = df.iloc[topIndices].copy()
    candidates['bm25Score'] = [scores[i] for i in topIndices]

    return candidates

def retrieveAll(pairs, df, bm25, topK=50):
    results = []

    for _, row in pairs.iterrows():
        id = row['issue_id_1']
        text = df.loc[df['Issue id'] == id, 'text'].values[0]

        candidates = retrieveCandidates(text, bm25, df, topK)

        for _, candidate in candidates.iterrows():
            results.append({
                'queryId': id,
                'candidateId': candidate['Issue id'],
                'bm25Score': candidate['bm25Score'],
                'isDup': 1 if candidate['Issue id'] == row['issue_id_2'] else 0
            })

    return pd.DataFrame(results)