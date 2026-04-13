import urllib.request
import zipfile
import os

url = "https://github.com/coqui-ai/TTS/archive/refs/heads/dev.zip"
print("Downloading TTS dev archive...")
urllib.request.urlretrieve(url, "TTS-dev.zip")
print("Extracting...")
with zipfile.ZipFile("TTS-dev.zip", 'r') as zip_ref:
    zip_ref.extractall(".")
os.rename("TTS-dev", "TTS_repo")
print("Done.")
