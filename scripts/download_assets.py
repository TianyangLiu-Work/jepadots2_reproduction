"""Download pinned, public source assets; verify LFS SHA256 before use."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def api(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(item):
    path = ROOT / item["local_path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    expected = item.get("sha256")
    if path.exists() and (not item.get("size") or path.stat().st_size == item["size"]):
        if not expected or sha256(path) == expected:
            print(f"verified {item['local_path']}", flush=True)
            return
    partial = path.with_name(path.name + ".part")
    subprocess.run(["curl", "-fLsS", "--retry", "5", "--connect-timeout", "30",
                    "--continue-at", "-", item["url"], "-o", str(partial)], check=True)
    actual = sha256(partial)
    if expected and actual != expected:
        raise ValueError(f"SHA256 mismatch: {path}")
    if item.get("size") and partial.stat().st_size != item["size"]:
        raise ValueError(f"File size mismatch: {path}")
    partial.replace(path)
    print(f"downloaded {item['local_path']} sha256={actual}", flush=True)


def hf_files(repo, kind):
    info = api(f"https://huggingface.co/api/{kind}/{repo}")
    revision = info["sha"]
    tree = api(f"https://huggingface.co/api/{kind}/{repo}/tree/{revision}?recursive=true&limit=1000")
    if not isinstance(tree, list):
        raise ValueError(f"Unexpected repository tree: {repo}")
    return revision, tree


def hf_item(repo, kind, revision, entry, local):
    prefix = "datasets/" if kind == "datasets" else ""
    return dict(repo=repo, revision=revision, source_path=entry["path"],
                url=f"https://huggingface.co/{prefix}{repo}/resolve/{revision}/{entry['path']}",
                local_path=str(local), size=entry["size"],
                sha256=entry.get("lfs", {}).get("oid"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["pair", "all", "none"], default="all")
    parser.add_argument("--skip-models", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    items = []
    if not args.skip_models:
        repo = "CokeAnd1ce/JEPA_WAM"
        revision, tree = hf_files(repo, "models")
        base = "checkpoints/pretrained_vlm/prism-qwen25-vjepa21-vitl-384px+0_5b+stage-finetune+x7/"
        for entry in tree:
            if entry["path"] in [base + "config.json", base + "checkpoints/latest-checkpoint.pt"]:
                items.append(hf_item(repo, "models", revision, entry,
                                    Path("assets/base_vlm") / Path(entry["path"]).name))
        repo = "Qwen/Qwen2.5-0.5B"
        revision, tree = hf_files(repo, "models")
        for entry in tree:
            if entry["path"] in {"config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"}:
                items.append(hf_item(repo, "models", revision, entry, Path("assets/qwen") / entry["path"]))
        items.append(dict(url="https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt",
                          local_path="assets/vjepa2_1_vitl_dist_vitG_384.pt"))
    if args.data != "none":
        repo = "yifengzhu-hf/LIBERO-datasets"
        revision, tree = hf_files(repo, "datasets")
        for entry in tree:
            path = entry["path"]
            if not path.endswith(".hdf5") or path.split("/")[0] not in {
                "libero_spatial", "libero_object", "libero_goal", "libero_10"
            }:
                continue
            if args.data == "pair" and path not in {
                "libero_goal/put_the_bowl_on_the_plate_demo.hdf5",
                "libero_goal/put_the_bowl_on_the_stove_demo.hdf5",
            }:
                continue
            items.append(hf_item(repo, "datasets", revision, entry, Path("data/libero") / path))
    manifest = ROOT / f"references/download_manifest_{args.data}.json"
    manifest.write_text(json.dumps(items, indent=2) + "\n")
    print(f"{len(items)} assets; known bytes {sum(i.get('size', 0) for i in items):,}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(download, items))


if __name__ == "__main__":
    main()
