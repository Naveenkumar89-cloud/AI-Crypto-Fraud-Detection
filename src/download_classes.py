import requests

url = "https://huggingface.co/datasets/yhoma/elliptic-bitcoin-dataset/resolve/main/elliptic_txs_classes.csv"

output_file = "data/elliptic_txs_classes.csv"

print("Downloading dataset...")

response = requests.get(url, stream=True, timeout=60)
response.raise_for_status()

with open(output_file, "wb") as file:
    for chunk in response.iter_content(chunk_size=1024 * 1024):
        if chunk:
            file.write(chunk)

print("Download completed!")