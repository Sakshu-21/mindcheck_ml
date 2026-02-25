import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Load
df = pd.read_csv('mental-heath-in-tech-2016_20161114.csv')

# Check our target column
print(df['Do you currently have a mental health disorder?'].value_counts())