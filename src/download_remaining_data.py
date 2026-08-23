import requests
import os

files = {
    "elliptic_txs_edgelist.csv":
        "https://huggingface.co/datasets/yhoma/elliptic-bitcoin-dataset/resolve/main/elliptic_txs_edgelist.csv",

    "elliptic_txs_features.csv":
        "https://huggingface.co/datasets/yhoma/elliptic-bitcoin-dataset/resolve/main/elliptic_txs_features.csv"
}

os.makedirs("data", exist_ok=True)

for filename, url in files.items():

    output_path = os.path.join("data", filename)

    print(f"\nDownloading {filename}...")

    response = requests.get(url, stream=True, timeout=120)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))
    downloaded = 0

    with open(output_path, "wb") as file:

        for chunk in response.iter_content(chunk_size=1024 * 1024):

            if chunk:
                file.write(chunk)
                downloaded += len(chunk)

                if total_size:
                    percent = downloaded * 100 / total_size
                    print(
                        f"\rProgress: {percent:.1f}%",
                        end=""
                    )

    print(f"\n{filename} downloaded successfully.")

print("\nAll downloads completed!")