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
from severity.prepend import prependSeverity
from severity.scoreadjust import adjustScores
from evaluation.metrics import computeMetrics, computeMap, computeMrr, errorAnalysis, severityDisagreementAnalysis

#this file is for RQ3

def runRQ3():
    print("RQ3 - Severity Aware")

    #preprocessing data
    firefox = cleanData(pd.read_csv("data/raw/firefox/firefox_bugs.csv"))
    firefoxCombined = pd.read_csv("data/raw/firefox/firefox_bugs-combined.csv")
    cassandra = cleanData(pd.read_csv("data/raw/cassandra/cassandra_bugs.csv"))
    cassandraCombined = pd.read_csv("data/raw/cassandra/cassandra_bugs-combined.csv")
    
    firefoxPairs = buildPairs(firefox, firefoxCombined)
    firefoxPairs.to_csv("data/rq3/firefoxPairs.csv", index=False)
    cassandraPairs = buildPairs(cassandra, cassandraCombined)
    cassandraPairs.to_csv("data/rq3/cassandraPairs.csv", index=False)
    firefoxPairs = balance(firefoxPairs)
    cassandraPairs = balance(cassandraPairs)
    trainPairs, testPairs = splitData(firefoxPairs)

    print("Firefox test pairs shape:", testPairs.shape)
    print("Cassandra pairs shape:", cassandraPairs.shape)

    #get training ids
    trainIds = set(trainPairs['issue_id_1']).union(set(trainPairs['issue_id_2']))

    model = loadModel()

    #part 1: simply prepending severity
    print("part 1: prepending")

    #prepend data
    firefoxPrepended = prependSeverity(firefox)
    cassandraPrepended = prependSeverity(cassandra)

    #trainIssuesPrepended = firefoxPrepended[firefoxPrepended['Issue id'].isin(trainIds)]
    bm25Prepended = buildIndex(firefoxPrepended)
    bm25PrependedC = buildIndex(cassandraPrepended)

    #within project
    print("firefox testing")
    firefoxPrCand = retrieveAll(testPairs, firefoxPrepended, bm25Prepended)
    print("retrieval done")
    firefoxPrReranked = rerankAll(testPairs, firefoxPrepended, firefoxPrCand, model)
    print("reranking done")
    prependMetricsF = computeMetrics(firefoxPrReranked)
    prependMAPF = computeMap(firefoxPrReranked)
    prependMRRF = computeMrr(firefoxPrReranked)

    #cross project
    print("cassandra testing")
    cassandraPrCand = retrieveAll(cassandraPairs, cassandraPrepended, bm25PrependedC)
    print("retrieval done")
    cassandraPrReranked = rerankAll(cassandraPairs, cassandraPrepended, cassandraPrCand, model)
    print("reranking done")
    prependMetricsC = computeMetrics(cassandraPrReranked)
    prependMAPC = computeMap(cassandraPrReranked)
    prependMRRC = computeMrr(cassandraPrReranked)

    #part 2: readjusting score
    print("part 2: readjusting score")

    #trainIssues = firefox[firefox['Issue id'].isin(trainIds)]
    bm25 = buildIndex(firefox)
    bm25C = buildIndex(cassandra)

    #within project
    print("firefox testing")
    firefoxAdjCand = retrieveAll(testPairs, firefox, bm25)
    print("retrieval done")
    firefoxAdjReranked = rerankAll(testPairs, firefox, firefoxAdjCand, model)
    print("reranking done")
    firefoxAdjusted = adjustScores(firefoxAdjReranked, firefox)
    print("adjustment done")
    adjustMetricsF = computeMetrics(firefoxAdjusted)
    adjustMAPF = computeMap(firefoxAdjusted)
    adjustMRRF = computeMrr(firefoxAdjusted)

    #cross project
    print("cassandra testing")
    cassandraAdjCand = retrieveAll(cassandraPairs, cassandra, bm25C)
    print("retrieval done")
    cassandraAdjReranked = rerankAll(cassandraPairs, cassandra, cassandraAdjCand, model)
    print("reranking done")
    cassandraAdjusted = adjustScores(cassandraAdjReranked, cassandra)
    print("adjustment done")
    adjustMetricsC = computeMetrics(cassandraAdjusted)
    adjustMAPC = computeMap(cassandraAdjusted)
    adjustMRRC = computeMrr(cassandraAdjusted)

    #analysis
    print("error analysis")
    falsePos, falseNeg = errorAnalysis(firefoxAdjusted)
    print("severity disagreement analysis")
    disagreement = severityDisagreementAnalysis(firefoxAdjusted, firefox)

    #save
    firefoxPrReranked.to_csv("results/rq3PrependFirefox.csv", index=False)
    cassandraPrReranked.to_csv("results/rq3PrependCassandra.csv", index=False)
    firefoxAdjusted.to_csv("results/rq3AdjustedFirefox.csv", index=False)
    cassandraAdjusted.to_csv("results/rq3AdjustedCassandra.csv", index=False)

    prependFirefox = pd.DataFrame([{
        'precision': prependMetricsF['precision'],
        'recall': prependMetricsF['recall'],
        'f1Macro': prependMetricsF['f1Macro'],
        'f1PerClass0': prependMetricsF['f1PerClass0'],
        'f1PerClass1': prependMetricsF['f1PerClass1'],
        'MAP': prependMAPF,
        'MRR': prependMRRF,
    }])
    prependCassandra = pd.DataFrame([{
        'precision': prependMetricsC['precision'],
        'recall': prependMetricsC['recall'],
        'f1Macro': prependMetricsC['f1Macro'],
        'f1PerClass0': prependMetricsC['f1PerClass0'],
        'f1PerClass1': prependMetricsC['f1PerClass1'],
        'MAP': prependMAPC,
        'MRR': prependMRRC,
    }])
    adjustFirefox = pd.DataFrame([{
        'precision': adjustMetricsF['precision'],
        'recall': adjustMetricsF['recall'],
        'f1Macro': adjustMetricsF['f1Macro'],
        'f1PerClass0': adjustMetricsF['f1PerClass0'],
        'f1PerClass1': adjustMetricsF['f1PerClass1'],
        'MAP': adjustMAPF,
        'MRR': adjustMRRF,
    }])
    adjustCassandra = pd.DataFrame([{
            'precision': adjustMetricsC['precision'],
            'recall': adjustMetricsC['recall'],
            'f1Macro': adjustMetricsC['f1Macro'],
            'f1PerClass0': adjustMetricsC['f1PerClass0'],
            'f1PerClass1': adjustMetricsC['f1PerClass1'],
            'MAP': adjustMAPC,
            'MRR': adjustMRRC,
    }])

    falsePos.to_csv("results/rq3FalsePositives.csv", index=False)
    falseNeg.to_csv("results/rq3FalseNegatives.csv", index=False)
    disagreement.to_csv("results/rq3Disagreement.csv", index=False)

    prependFirefox.to_csv("results/rq3PrependFirefoxMetrics.csv", index=False)
    adjustFirefox.to_csv("results/rq3AdjustFirefoxMetrics.csv", index=False)
    prependCassandra.to_csv("results/rq3PrependCassandraMetrics.csv", index=False)
    adjustCassandra.to_csv("results/rq3AdjustCassandraMetrics.csv", index=False)

    print("rq3 done")

if __name__ == "__main__":
    runRQ3()