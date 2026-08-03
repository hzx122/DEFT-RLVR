"""
修复 verl 保存的 checkpoint 中 vision 权重的 key 前缀问题。
model.language_model.visual.* -> model.visual.*

默认原地修改，不备份。
"""

import argparse
from pathlib import Path

OLD_PREFIX = "model.language_model.visual."
NEW_PREFIX = "model.visual."


def rename_key(k: str) -> str:
    if k.startswith(OLD_PREFIX):
        return NEW_PREFIX + k[len(OLD_PREFIX):]
    return k


def fix_single_file(model_file: Path):
    """处理单文件 safetensors 格式"""
    from safetensors.torch import load_file, save_file

    print(f"Loading {model_file}...")
    state_dict = load_file(model_file)
    print(f"Total parameters: {len(state_dict)}")

    # 检查是否需要重命名
    needs_rename = any(k.startswith(OLD_PREFIX) for k in state_dict.keys())

    if not needs_rename:
        print("No keys need renaming. Model is already in correct format.")
        return False

    # 重命名 key
    new_state_dict = {}
    renamed_count = 0

    for key, value in state_dict.items():
        new_key = rename_key(key)
        if new_key != key:
            renamed_count += 1
        new_state_dict[new_key] = value

    print(f"Renamed {renamed_count} keys")
    print(f"Saving to {model_file}...")
    save_file(new_state_dict, model_file)
    print("Done!")

    return True


def fix_sharded_format(checkpoint_dir: Path):
    """处理分片 safetensors 格式"""
    import json
    from safetensors import safe_open
    from safetensors.torch import save_file

    index_file = checkpoint_dir / "model.safetensors.index.json"

    print(f"Loading {index_file}...")
    with open(index_file) as f:
        index = json.load(f)

    # 保存原始 weight_map 用于查找受影响的 shard
    orig_weight_map = index["weight_map"].copy()

    # 修复 index
    new_weight_map = {}
    renamed_count = 0
    for k, v in index["weight_map"].items():
        new_k = rename_key(k)
        if new_k != k:
            renamed_count += 1
        new_weight_map[new_k] = v

    if renamed_count == 0:
        print("No keys need renaming. Model is already in correct format.")
        return False

    index["weight_map"] = new_weight_map

    print(f"Fixed index: renamed {renamed_count} keys")

    # 找出需要重写的 shard（使用原始 weight_map）
    affected_shards = set()
    for k, v in orig_weight_map.items():
        if k.startswith(OLD_PREFIX):
            affected_shards.add(v)

    print(f"Shards needing rewrite: {len(affected_shards)}")

    # 重写受影响的 shard
    for shard in affected_shards:
        shard_file = checkpoint_dir / shard
        print(f"Rewriting {shard} ...")

        tensors = {}
        metadata = None
        with safe_open(shard_file, framework="pt") as f:
            metadata = f.metadata()
            for key in f.keys():
                new_key = rename_key(key)
                tensors[new_key] = f.get_tensor(key)

        save_file(tensors, shard_file, metadata=metadata)
        print(f"  Done, {len(tensors)} tensors written")

    # 保存修正后的 index
    with open(index_file, "w") as f:
        json.dump(index, f, indent=2)
    print(f"Saved {index_file}")

    return True


def main():
    parser = argparse.ArgumentParser(
        description="修复 verl checkpoint 中 vision 权重的 key 前缀问题（原地修改）"
    )
    parser.add_argument(
        "checkpoint_dir",
        type=str,
        help="checkpoint 目录路径"
    )

    args = parser.parse_args()

    checkpoint_dir = Path(args.checkpoint_dir)
    if not checkpoint_dir.exists():
        print(f"Error: Directory does not exist: {checkpoint_dir}")
        return

    print(f"Checkpoint: {checkpoint_dir}")
    print()

    # 检测格式
    single_file = checkpoint_dir / "model.safetensors"
    index_file = checkpoint_dir / "model.safetensors.index.json"

    if single_file.exists():
        print("Detected: single-file format")
        success = fix_single_file(single_file)
    elif index_file.exists():
        print("Detected: sharded format")
        success = fix_sharded_format(checkpoint_dir)
    else:
        print("Error: Neither model.safetensors nor model.safetensors.index.json found")
        return

    if success:
        print("\nAll done!")
    else:
        print("\nNo changes made.")


if __name__ == "__main__":
    main()
