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
from evaluation.metrics import computeMetrics, computeMap, computeMrr

#this file is for RQ2

def runRQ2():
    print("RQ2 - Cross Project (Project 1: Firefox, Project 2: Cassandra)")

    #preprocessing data
    firefox = cleanData(pd.read_csv("data/raw/firefox/firefox_bugs.csv"))
    firefoxCombined = pd.read_csv("data/raw/firefox/firefox_bugs-combined.csv")
    cassandra = cleanData(pd.read_csv("data/raw/cassandra/cassandra_bugs.csv"))
    cassandraCombined = pd.read_csv("data/raw/cassandra/cassandra_bugs-combined.csv")
    firefoxPairs = buildPairs(firefox, firefoxCombined)
    firefoxPairs.to_csv("data/rq2/firefoxPairs.csv", index=False)
    cassandraPairs = buildPairs(cassandra, cassandraCombined)
    cassandraPairs.to_csv("data/rq2/cassandraPairs.csv", index=False)

    firefoxPairs = balance(firefoxPairs)
    trainPairs, _ = splitData(firefoxPairs)
    cassandraPairs = balance(cassandraPairs)

    #get training data
    #trainIds = set(trainPairs['issue_id_1']).union(set(trainPairs['issue_id_2']))
    #trainIssues = firefox[firefox['Issue id'].isin(trainIds)]

    #build bm25 & model
    print("preparing models")
    bm25 = buildIndex(cassandra)
    model = loadModel()

    #test
    print("retireving")
    bm25Candidates = retrieveAll(cassandraPairs, cassandra, bm25)
    print("reranking")
    reranked = rerankAll(cassandraPairs, cassandra, bm25Candidates, model)

    metrics = computeMetrics(reranked)
    MAP = computeMap(reranked)
    MRR = computeMrr(reranked)

    #save
    reranked.to_csv("results/rq2Results.csv", index=False)

    metricResults = pd.DataFrame([{
        'precision': metrics['precision'],
        'recall': metrics['recall'],
        'f1Macro': metrics['f1Macro'],
        'f1PerClass0': metrics['f1PerClass0'],
        'f1PerClass1': metrics['f1PerClass1'],
        'MAP': MAP,
        'MRR': MRR,
    }])

    metricResults.to_csv("results/rq2Metrics.csv", index=False)

    print("rq2 done")

if __name__ == "__main__":
    runRQ2()