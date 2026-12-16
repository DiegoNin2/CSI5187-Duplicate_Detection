import pandas as pd

SEVERITYNORMALIZE = {
    #Firefox
    'P1': 'critical',
    'P2': 'high',
    'P3': 'medium',
    'P4': 'low',
    'P5': 'low',
    '--': None,
    #Cassandra
    'Urgent': 'critical',
    'High': 'high',
    'Normal': 'medium',
    'Low': 'low',
}

def normalizePriority(priority):
    return SEVERITYNORMALIZE.get(priority, None)

def adjustScores(reranked, issues, boost=1.1, penalty=0.9):
    reranked = reranked.copy()

    adjustedScores = []

    for _, row in reranked.iterrows():
        priority = issues.loc[issues['Issue id'] == row['queryId'], 'Priority'].values[0]
        candPriority = issues.loc[issues['Issue id'] == row['candidateId'], 'Priority'].values[0]

        score = row['crossEncoderScore']

        #normalize priority labels
        queryNormalized = normalizePriority(priority)
        candNormalized = normalizePriority(candPriority)

        #skip if missing
        if queryNormalized is None or candNormalized is None:
            adjustedScores.append(score)
            continue

        #boost if same, penalize if not
        if queryNormalized == candNormalized:
            adjustedScores.append(score * boost)
        else:
            adjustedScores.append(score * penalty)


    reranked['adjustedScores'] = adjustedScores
    reranked = reranked.sort_values('adjustedScores', ascending=False)

    return reranked