import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score
import numpy as np

#this is going to contain a mix of stuff so it'll be a bit big

#--Metrics section--
def computeMetrics(reranked, threshold=0.5):
    reranked = reranked.copy()

    scoreCol = 'adjustedScore' if 'adjustedScore' in reranked.columns else 'crossEncoderScore'

    reranked[scoreCol] = 1 / (1 + np.exp(-reranked[scoreCol]))

    reranked['predicted'] = (reranked[scoreCol] >= threshold).astype(int)

    precision = precision_score(reranked['isDup'], reranked['predicted'], zero_division=0)
    recall = recall_score(reranked['isDup'], reranked['predicted'], zero_division=0)
    f1Macro = f1_score(reranked['isDup'], reranked['predicted'], average='macro', zero_division=0)
    f1PerClass = f1_score(reranked['isDup'], reranked['predicted'], average=None, zero_division=0)

    print(f"Precision: {precision:.4f} \n Recall: {recall:.4f} \n Macro F1: {f1Macro:.4f} \n F1 Per Class: {[round(x, 4) for x in f1PerClass]}")

    return {
        'precision': precision,
        'recall': recall,
        'f1Macro': f1Macro,
        'f1PerClass0': f1PerClass[0],
        'f1PerClass1': f1PerClass[1],
    }

def computeMap(reranked):
    averagePrecisions = []

    for id in reranked['queryId'].unique():
        results = reranked[reranked['queryId'] == id].copy()

        scoreCol = 'adjustedScore' if 'adjustedScore' in results.columns else 'crossEncoderScore'

        results = results.sort_values(scoreCol, ascending=False)

        relevant = results["isDup"].values

        if relevant.sum() == 0:
            continue

        precisions = []
        numRelevant = 0

        for i, r in enumerate(relevant):
            if r == 1:
                numRelevant += 1
                precisions.append(numRelevant / (i+1))

        averagePrecisions.append(np.mean(precisions))

    mapScore = np.mean(averagePrecisions)
    print(f"MAP: {mapScore:.4f}")
    return mapScore

def computeMrr(reranked):
    reciprocalRanks = []

    for id in reranked['queryId'].unique():
            results = reranked[reranked['queryId'] == id].copy()
    
            scoreCol = 'adjustedScore' if 'adjustedScore' in results.columns else 'crossEncoderScore'
    
            results = results.sort_values(scoreCol, ascending=False)
    
            for rank, (_, row) in enumerate(results.iterrows(), start=1):
                if row['isDup'] == 1:
                    reciprocalRanks.append(1 / rank)
                    break
                else:
                    reciprocalRanks.append(0)
    
    mrrScore = np.mean(reciprocalRanks)
    print(f"MRR: {mrrScore:.4f}")
    return mrrScore

#def recallAtK(candidates, k=50):
#    total = 0
#    found = 0
#    for id in candidates['queryId'].unique():
#        results = candidates[candidates['queryId'] == id].head(k)
#        total += 1
#        if results['isDup'].sum() > 0:
#            found += 1
#    print(f"Recall at {k}: {found}/{total} = {found/total:.4f}")
#    return found / total 

#--Error Analysis section--

def errorAnalysis(reranked, threshold=0.5):
    reranked = reranked.copy()

    scoreCol = 'adjustedScore' if 'adjustedScore' in reranked.columns else 'crossEncoderScore'

    reranked['predicted'] = (reranked[scoreCol] >= threshold).astype(int)

    falsePos = reranked[(reranked['predicted'] == 1) & (reranked['isDup'] == 0)]
    falseNeg = reranked[(reranked['predicted'] == 0) & (reranked['isDup'] == 1)]

    print(f"False Positives: {len(falsePos)}")
    print(f"False Negatives: {len(falseNeg)}")

    return falsePos, falseNeg

#--Severity Disagreement section--

def severityDisagreementAnalysis(reranked, issues, threshold=0.5):
    reranked = reranked.copy()
    
    scoreCol = 'adjustedScore' if 'adjustedScore' in reranked.columns else 'crossEncoderScore'
    
    reranked['predicted'] = (reranked[scoreCol] >= threshold).astype(int)

    priorityMap = issues.set_index('Issue id')['Priority'].to_dict()
    reranked['queryPriority'] = reranked['queryId'].map(priorityMap)
    reranked['candidatePriority'] = reranked['candidateId'].map(priorityMap)

    disagreement = reranked[
        (reranked['queryPriority'] != reranked['candidatePriority']) &
        (reranked['queryPriority'] != '--') &
        (reranked['candidatePriority'] != '--')
        ]

    print(f"total pairs with severity disagreement: {len(disagreement)}")
    print(f"duplicates within disagreement: {disagreement['isDup'].sum()}")

    if len(disagreement) > 0:
        f1 = f1_score(disagreement['isDup'], disagreement['predicted'], average="macro", zero_division=0)
        print(f"macro f1 on disagreement: {f1:.4f}")

    return disagreement