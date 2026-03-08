import os
import requests
import zipfile
from tqdm import tqdm
import librosa
import numpy as np


# ------------------------------------------------------------
# Download helper
# ------------------------------------------------------------
def download(url, dest):
    try:
        print(f"\nDownloading: {url}")
        r = requests.get(url, stream=True)
        total = int(r.headers.get("content-length", 0))

        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=os.path.basename(dest)
        ) as bar:
            for data in r.iter_content(chunk_size=1024):
                f.write(data)
                bar.update(len(data))

        return True

    except Exception as e:
        print(f" Download failed: {url}\n{e}")
        return False


# ------------------------------------------------------------
# Extract helper
# ------------------------------------------------------------
def extract_zip(zip_path, out_folder):
    if not os.path.exists(zip_path):
        print(f" ZIP not found → {zip_path}")
        return False

    if not zipfile.is_zipfile(zip_path):
        print(f" Not a valid ZIP → {zip_path}")
        return False

    print(f"Extracting → {zip_path}")
    try:
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(out_folder)
        print(f" Extracted to: {out_folder}")
        return True
    except Exception as e:
        print(f" Extract error: {e}")
        return False


# ------------------------------------------------------------
# Find all WAV files + extract MFCC features
# ------------------------------------------------------------
def process_audio(root_folder):
    X, y = [], []

    print("\n Scanning for WAV files...")

    for root, dirs, files in os.walk(root_folder):
        wavs = [f for f in files if f.lower().endswith(".wav")]

        for file in wavs:
            path = os.path.join(root, file)
            label = os.path.basename(root)  # folder = label

            try:
                audio, sr = librosa.load(path, sr=16000)
                mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
                mfcc_mean = np.mean(mfcc.T, axis=0)

                X.append(mfcc_mean)
                y.append(label)

            except Exception as e:
                print(f" Error reading {path} → {e}")

    print(f"\n✔ Total WAV files processed: {len(X)}")
    return np.array(X), np.array(y)


# ------------------------------------------------------------
# Dataset Direct Links (Working)
# ------------------------------------------------------------
DATASETS = {
    "RAVDESS": "https://zenodo.org/record/1188976/files/Audio_Speech_Actors_01-24.zip",
    "CREMA-D": "https://github.com/CheyneyComputerScience/CREMA-D/raw/master/AudioWAV.zip",
    "SAVEE": "https://yanndubs.github.io/downloads/SAVEE.zip",
    "TESS": "https://dataverse.scholarsportal.info/api/access/datafile/527304",
    "EMOVO": "https://huggingface.co/datasets/antoine77340/EMOVO/resolve/main/EMOVO.zip",
}


# ------------------------------------------------------------
# MAIN PROCESS
# ------------------------------------------------------------
if __name__ == "__main__":
    os.makedirs("datasets", exist_ok=True)
    os.makedirs("extracted", exist_ok=True)
    os.makedirs("content", exist_ok=True)

    # STEP 1 — Download all datasets
    for name, url in DATASETS.items():
        zip_path = f"datasets/{name}.zip"

        if not os.path.exists(zip_path):
            ok = download(url, zip_path)
            if not ok:
                print(f"⚠ Skipping {name} due to download error.")
                continue
        else:
            print(f"✔ {name} already downloaded.")

        # STEP 2 — Extract
        extract_folder = f"extracted/{name}"
        os.makedirs(extract_folder, exist_ok=True)

        ok = extract_zip(zip_path, extract_folder)
        if not ok:
            print(f"⚠ Skipping {name} due to extraction error.")

    # STEP 3 — Process all audio
    X, y = process_audio("extracted")

    # STEP 4 — Save
    np.save("content/X.npy", X)
    np.save("content/y.npy", y)

    print("\n============================")
    print(" FINAL RESULT")
    print("============================")
    print(" X.npy saved → content/X.npy")
    print(" y.npy saved → content/y.npy")
    print(" Total samples:", len(X))
    print("Labels:", set(y))
