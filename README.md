Course project for CSI5187 about duplicate issue detection with severity injection across software projects.

rank_bm25, sentence-transformers, scikit-learn, pandas and numpy are required
install by: pip install rank_bm25 sentence-transformers scikit-learn pandas numpy

Raw data files used were from the GitBugs dataset by Patel et al. The dataset is not included and must be downloaded separately.
After downloading, please put them in the following structure:
data/raw/firefox/
data/raw/cassandra/

Run files in experiments folder to produce results:
python experiments/withinproject.py
python experiments/crossproject.py
python experiments/severityaware.py

Additionally, ignore the a files inside the data folders. I got a bit lazy in making them show up.
