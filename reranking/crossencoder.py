from sentence_transformers import CrossEncoder
import pandas as pd

def loadModel():
    model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L6-v2')
    return model

def rerankCandidates(text, candidates, issues, model):
    #get the pairs of (query, candidate) texts
    pairs = []
    for _, candidate in candidates.iterrows():
        candidateText = issues.loc[issues['Issue id'] == candidate['candidateId'], 'text'].values[0]
        pairs.append((text, candidateText))

    #score them
    scores = model.predict(pairs)

    candidates = candidates.copy()
    candidates['crossEncoderScore'] = scores

    #rerank based on cross encoder score
    candidates = candidates.sort_values('crossEncoderScore', ascending=False)

    return candidates

def rerankAll(pairs, issues, candidates, model):
    results = []

    for id in pairs['issue_id_1'].unique():
        text = issues.loc[issues['Issue id'] == id, 'text'].values[0]

        #get current bm25 candidates
        qCandidates = candidates[candidates['queryId'] == id].copy()

        #rerank
        reranked = rerankCandidates(text, qCandidates, issues, model)
        results.append(reranked)

    return pd.concat(results, ignore_index=True)