
from huggingface_hub.utils import RepositoryNotFoundError, HfHubHTTPError
from huggingface_hub import HfApi, create_repo, hf_hub_download # Added hf_hub_download
import os
import shutil # Added for shutil.copyfile

# Hugging Face token: It's recommended to use os.getenv("HF_TOKEN") for security
# HF_TOKEN is intentionally removed from here to prevent hardcoding secrets.
# Ensure HF_TOKEN is set as an environment variable in your Colab environment or GitHub Actions.

# Initialize API client using the token from environment variables
api = HfApi(token=os.getenv("HF_TOKEN"))

repo_id = "Rrohit11/Tourism-Dataset-Final"
repo_type = "dataset"

# Define where the data should be located *relative to the script's execution*
# The script is in tourism_project/model_building/
script_dir = os.path.dirname(os.path.abspath(__file__))
local_data_dir = os.path.join(script_dir, "..", "data")
os.makedirs(local_data_dir, exist_ok=True) # Ensure data directory exists

# Define the local path for the downloaded file
LOCAL_FILE_NAME = "tourism.csv"
local_file_path = os.path.join(local_data_dir, LOCAL_FILE_NAME)

DATASET_REPO_HF = "Rrohit11/Tourism-Dataset-Final" # The source repo on HF
DATASET_FILE_HF = "tourism_final.csv" # The file name within the source repo

# Download the dataset directly within the script's context
print(f"Downloading '{DATASET_FILE_HF}' from '{DATASET_REPO_HF}' to cache...")
downloaded_cache_path = hf_hub_download(repo_id=DATASET_REPO_HF, filename=DATASET_FILE_HF, repo_type="dataset")

# Copy the downloaded file from cache to the desired local path
print(f"Copying data from '{downloaded_cache_path}' to '{local_file_path}'...")
shutil.copyfile(downloaded_cache_path, local_file_path)
print(f"Successfully ensured '{LOCAL_FILE_NAME}' is present at '{local_file_path}'.")

print(f"Attempting to upload local file from: {local_file_path}")
print(f"Does the file exist at this path? {os.path.exists(local_file_path)}") # Added check
print(f"Is it a regular file? {os.path.isfile(local_file_path)}") # Added check for file type

# Step 1: Check if the space exists
try:
    api.repo_info(repo_id=repo_id, repo_type=repo_type)
    print(f"Dataset '{repo_id}' already exists. Using it.")
except RepositoryNotFoundError:
    print(f"Dataset '{repo_id}' not found. Creating new space...")
    create_repo(repo_id=repo_id, repo_type=repo_type, private=False)
    print(f"Dataset '{repo_id}' created.")

# Upload the specific file to the root of the repository
api.upload_file(
    path_or_fileobj=local_file_path,
    path_in_repo="tourism.csv", # This ensures the file is at the root
    repo_id=repo_id,
    repo_type=repo_type,
)
print("Data uploaded to Hugging Face Hub successfully.")
