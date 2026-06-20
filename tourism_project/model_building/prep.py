# for data manipulation
import pandas as pd
import sklearn
# for creating a folder
import os
# for data preprocessing and pipeline creation
from sklearn.model_selection import train_test_split
# for converting text data in to numerical representation
from sklearn.preprocessing import LabelEncoder
# for hugging face space authentication to upload files
from huggingface_hub import login, HfApi


# Hugging Face token: It's recommended to use os.getenv("HF_TOKEN") for security
# HF_TOKEN is intentionally removed from here to prevent hardcoding secrets.
# Ensure HF_TOKEN is set as an environment variable in your Colab environment or GitHub Actions.

# Define constants for the dataset and output paths
# Initialize API client directly with the token from environment variables
api = HfApi(token=os.getenv("HF_TOKEN"))

# Define the local path for the input dataset
# The script is in tourism_project/model_building/
script_dir = os.path.dirname(os.path.abspath(__file__))
local_tourism_csv_path = os.path.join(script_dir, "..", "data", "tourism.csv")
local_tourism_csv_path = os.path.abspath(local_tourism_csv_path) # Ensure it's an absolute path

df = pd.read_csv(local_tourism_csv_path) # Load from local path
print("Dataset loaded successfully.")

# Define the target variable for the classification task
target_col = 'ProdTaken'

# Drop unique identifier column (not useful for modeling)
df.drop(columns=['CustomerID'], inplace=True)

# Drop the unnamed index column if it exists
df.drop(columns=['Unnamed: 0'], errors='ignore', inplace=True)


 # Encode categorical columns
label_encoder = LabelEncoder()
df['TypeofContact'] = label_encoder.fit_transform(df['TypeofContact'])
df['Occupation'] = label_encoder.fit_transform(df['Occupation'])
df['Gender'] = label_encoder.fit_transform(df['Gender'])
df['ProductPitched'] = label_encoder.fit_transform(df['ProductPitched'])
df['MaritalStatus'] = label_encoder.fit_transform(df['MaritalStatus'])
df['Designation'] = label_encoder.fit_transform(df['Designation'])


# Split into X (features) and y (target)
X = df.drop(columns=[target_col])
y = df[target_col]

# Perform train-test split
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42
)

Xtrain.to_csv("Xtrain.csv",index=False)
Xtest.to_csv("Xtest.csv",index=False)
ytrain.to_csv("ytrain.csv",index=False)
ytest.to_csv("ytest.csv",index=False)


files = ["Xtrain.csv","Xtest.csv","ytrain.csv","ytest.csv"]

for file_path in files:
    api.upload_file(
        path_or_fileobj=file_path,
        path_in_repo=file_path.split("/")[-1],  # just the filename
        repo_id="Rrohit11/Tourism-Dataset-Final",
        repo_type="dataset",
    )
print("Prepared data (Xtrain, Xtest, ytrain, ytest) uploaded to Hugging Face Hub successfully.")
