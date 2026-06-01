from datasets import load_dataset
import json, os

os.makedirs("datasets/CNNDM", exist_ok=True)

ds = load_dataset("cnn_dailymail", "3.0.0")

def clean(x):
    return " ".join(x.replace("\n", " ").split())

def write_split(split, out_file, limit=None):
    with open(out_file, "w", encoding="utf-8") as f:
        data = ds[split]
        if limit:
            data = data.select(range(min(limit, len(data))))
        for ex in data:
            item = {
                "src": clean(ex["article"]),
                "trg": clean(ex["highlights"])
            }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

write_split("train", "datasets/CNNDM/train.jsonl", limit=50000)
write_split("validation", "datasets/CNNDM/valid.jsonl", limit=5000)
write_split("test", "datasets/CNNDM/test.jsonl", limit=5000)
