import pandas as pd
import re

def cleanText(text):
    if pd.isnull(text):
        return ""

    #lowercase it
    text = text.lower()

    #remove links
    text = re.sub(r'http\S+|www\S+', '', text)

    #remove special characters
    text = re.sub(r'[^a-z\s]', '', text)

    #remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text

def cleanData(df):
    df = df.copy()
    df['Issue id'] = df['Issue id'].astype(str)
    df['text'] = df.apply(
        lambda row: cleanText(row['Summary']) + ' ' + cleanText(row['Description'])
        if pd.notnull(row['Description'])
        else cleanText(row['Summary']),
        axis=1
    )

    df = df[['Issue id', 'Priority', 'text']]
    return df
