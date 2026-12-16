import pandas as pd

def prependSeverity(issues):
    issues = issues.copy()

    issues['text'] = issues.apply(lambda row: f"Priority: {row['Priority']}. {row['text']}" if row['Priority'] != '--' else row['text'], axis=1)

    return issues