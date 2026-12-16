import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from preprocessing.clean import cleanData
from preprocessing.split import splitData
from preprocessing.balance import balance
from preprocessing.buildPairs import buildPairs
from retrieval.bm25 import buildIndex, retrieveAll
from reranking.crossencoder import loadModel, rerankAll
from evaluation.metrics import computeMetrics, computeMap, computeMrr, recallAtK

#this file is for RQ1

def runRQ1():
    print("RQ1 - Within Project (Project: Firefox)")

    #preprocessing of data
    firefox = cleanData(pd.read_csv("data/raw/firefox/firefox_bugs.csv"))
    firefoxCombined = pd.read_csv("data/raw/firefox/firefox_bugs-combined.csv")
    pairs = buildPairs(firefox, firefoxCombined)
    pairs.to_csv("data/rq1/firefoxPairs.csv", index=False)

    pairs = balance(pairs)
    trainPairs, testPairs = splitData(pairs)

    #get training issues
    #trainIds = set(trainPairs['issue_id_1']).union(set(trainPairs['issue_id_2']))
    #trainIssues = firefox[firefox['Issue id'].isin(trainIds)]

    #build bm25
    print("handling bm25")
    bm25 = buildIndex(firefox)
    print("bm25 built")
    bm25Candidates = retrieveAll(testPairs, firefox, bm25)
    print("retrieval done")

    #evaluate bm25
    bm25Candidates['crossEncoderScore'] = bm25Candidates['bm25Score']
    bm25Metrics = computeMetrics(bm25Candidates)
    bm25MAP = computeMap(bm25Candidates)
    bm25MRR = computeMrr(bm25Candidates)
    recallAtK(bm25Candidates)

    #handle bm25 + crossencoder
    print("handling bm25 with crossencoder")
    model = loadModel()
    print("loaded model, reranking")
    reranked = rerankAll(testPairs, firefox, bm25Candidates, model)
    print("reranking done")

    rerankedMetrics = computeMetrics(reranked)
    rerankedMAP = computeMap(reranked)
    rerankedMRR = computeMrr(reranked)
    recallAtK(reranked)

    #save results
    reranked.to_csv("results/rq1RerankedResults.csv", index=False)

    bm25Full = pd.DataFrame([{
        'precision': bm25Metrics['precision'],
        'recall': bm25Metrics['recall'],
        'f1Macro': bm25Metrics['f1Macro'],
        'f1PerClass0': bm25Metrics['f1PerClass0'],
        'f1PerClass1': bm25Metrics['f1PerClass1'],
        'MAP': bm25MAP,
        'MRR': bm25MRR,
    }])
    rerankedFull = pd.DataFrame([{
        'precision': rerankedMetrics['precision'],
        'recall': rerankedMetrics['recall'],
        'f1Macro': rerankedMetrics['f1Macro'],
        'f1PerClass0': rerankedMetrics['f1PerClass0'],
        'f1PerClass1': rerankedMetrics['f1PerClass1'],
        'MAP': rerankedMAP,
        'MRR': rerankedMRR,
    }])

    bm25Full.to_csv("results/rq1BM25Metrics.csv", index=False)
    rerankedFull.to_csv("results/rq1RerankedMetrics.csv", index=False)

    print("rq1 complete")

if __name__ == "__main__":
    runRQ1()