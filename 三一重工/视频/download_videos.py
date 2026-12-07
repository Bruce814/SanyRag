"""把有本地文件的视频复制到脚本所在目录。

用法：
    python crcl_docs/w5/三一重工/视频/download_videos.py
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

VIDEO_DIR = Path(__file__).resolve().parent
INFO_FILE = VIDEO_DIR / "video_info.json"
SOURCE_DIR = (VIDEO_DIR.parents[3] / "课程设计" / "Week5:知识库和向量检索2"
              / "三一重工" / "视频")


def main() -> None:
    """读取视频索引，把有本地文件的视频复制到当前目录。"""
    videos = json.loads(INFO_FILE.read_text(encoding="utf-8"))["视频"]
    targets = [video for video in videos if video.get("本地文件")]
    copied = skipped = 0

    for video in targets:
        name = Path(video["本地文件"]).name
        source = SOURCE_DIR / name
        dest = VIDEO_DIR / name
        if not source.is_file():
            print(f"[源缺失] {name}")
            skipped += 1
            continue
        if dest.exists():
            print(f"[已存在] {name}")
            skipped += 1
            continue
        shutil.copy2(source, dest)
        print(f"[已复制] {name}")
        copied += 1

    print(f"\n完成：复制 {copied} 个，跳过 {skipped} 个，共 {len(targets)} 个视频。")
    print(f"目录：{VIDEO_DIR}")


if __name__ == "__main__":
    main()
