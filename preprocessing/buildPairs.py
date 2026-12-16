import random
import pandas as pd

def buildPairs(issues, duplicates):
    duplicates = duplicates.copy()
    duplicates.columns = ['issue_id_1', 'issue_id_2']
    duplicates['issue_id_1'] = duplicates['issue_id_1'].astype(str)
    duplicates['issue_id_2'] = duplicates['issue_id_2'].astype(str)

    #filter since full dataset + combined duplicate list was causing problems
    #basically only consider the ones that are in both
    all_ids = set(issues['Issue id'].values)
    mask = (
        duplicates['issue_id_1'].isin(all_ids) & 
        duplicates['issue_id_2'].isin(all_ids)
    )
    duplicates = duplicates[mask]

    duplicates['isDup'] = 1

    #build negative pairs
    allIds = issues['Issue id'].tolist()
    positiveSet = set(zip(duplicates['issue_id_1'], duplicates['issue_id_2']))

    negativePairs = []
    while len(negativePairs) < len(duplicates):
        id1, id2 = random.sample(allIds, 2)
        if (id1, id2) not in positiveSet and (id2, id1) not in positiveSet:
            negativePairs.append({'issue_id_1': id1, 'issue_id_2': id2, 'isDup': 0})

    negative = pd.DataFrame(negativePairs)
    pairs = pd.concat([duplicates, negative], ignore_index=True).sample(frac=1, random_state=42)
    return pairs.reset_index(drop=True)