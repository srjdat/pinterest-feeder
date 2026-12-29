import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from create_test_data import test_data
from train import load_checkpoint
from transformers import CLIPProcessor, CLIPModel

# pinterest_feeder1.pth -
# pinterest_feeder2.pth -

# use mps if on mac, cuda if on nvidia gpu, else cpu
if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

parser = argparse.ArgumentParser(description="Score the test images with a saved Pinterest Feeder model.")
parser.add_argument("--checkpoint", type=Path, default=Path("models/pinterest_feeder3_ensemble.pth"))
parser.add_argument("--timing-json", action="store_true", help="also print machine-readable run timings")
args = parser.parse_args()


def synchronize_device():
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


synchronize_device()
start = perf_counter()
model = load_checkpoint(args.checkpoint).to(device).eval()
synchronize_device()
checkpoint_time = perf_counter() - start
embedding_start = perf_counter()

# path is automatically set to test folder so no need right here but you can change it if test folder is somewhere else
data = test_data(path="tests/", device=device)
queries = ["red-haired anime character","blue-haired character","fashion inspiration","silver super car","winter coat","anime character"]
# print(data)

unique_images = list(set(item['image_filename'] for item in data))

validation_data = [
    item for item in data
    if item['image_filename'] in unique_images
]

embed_model = CLIPModel.from_pretrained('openai/clip-vit-base-patch32').to(device) # type: ignore
embed_model.eval()
process = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')

embedding_list = []

with torch.inference_mode():
    for image in data:

        for query in queries:
            text_info= process(text=query, return_tensors='pt', padding=True).to(device) # type: ignore
            text_features = embed_model.get_text_features(input_ids=text_info['input_ids'], attention_mask=text_info['attention_mask'])

            embedding_list.append(
                {
                    "embedding": torch.cat((image['image_embedding'], text_features.pooler_output), 1), # type: ignore
                    "query": query,
                    "image_filename": image['image_filename']
                }

            )


synchronize_device()
embedding_time = perf_counter() - embedding_start
inference_start = perf_counter()
scores = []
with torch.inference_mode():
    for embedding in embedding_list:
        score = model(embedding['embedding'][0])
        scores.append(torch.sigmoid(score).item())
synchronize_device()
inference_time = perf_counter() - inference_start
total_time = perf_counter() - start

for index, (embedding, score) in enumerate(zip(embedding_list, scores)):
    if index and index % len(queries) == 0:
        print()
    print(f"score: {round(score, 5)}, image: {embedding['image_filename']}, query: {embedding['query']}")

timings = {
    "checkpoint": str(args.checkpoint),
    "device": device,
    "images": len(data),
    "pairs": len(embedding_list),
    "checkpoint_seconds": checkpoint_time,
    "embedding_seconds": embedding_time,
    "inference_seconds": inference_time,
    "total_seconds": total_time,
}
print(f"\nTiming ({device}, {timings['pairs']} pairs)")
print(f"  Checkpoint loading: {checkpoint_time:.4f} s")
print(f"  CLIP embeddings:    {embedding_time:.4f} s")
print(f"  Classifier:         {inference_time:.4f} s")
print(f"  Total:              {total_time:.4f} s")
if args.timing_json:
    print("TIMING_JSON " + json.dumps(timings))
