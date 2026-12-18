"""Download and SHA-256 verify MeterRead-VN model weights from GitHub Releases."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_REPO = "TanNguyen234/meterread-vn"
DEFAULT_TAG = "v2.0.0"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def verify_entry(root: Path, rel_path: str, expected_bytes: int, expected_sha256: str) -> tuple[bool, str]:
    """Check whether local file exists and matches expected byte length and SHA-256."""
    target = root / rel_path
    if not target.is_file():
        return False, "missing"
    actual_bytes = target.stat().st_size
    if actual_bytes != expected_bytes:
        return False, f"size mismatch (expected {expected_bytes}, got {actual_bytes})"
    actual_sha = sha256_file(target)
    if actual_sha.lower() != expected_sha256.lower():
        return False, f"sha256 mismatch (expected {expected_sha256[:12]}..., got {actual_sha[:12]}...)"
    return True, "ok"


def download_file(url: str, dest: Path, expected_bytes: int, expected_sha256: str) -> None:
    """Download url atomically to dest via .tmp and verify size + SHA-256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "meterread-vn-downloader/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
            while chunk := resp.read(1024 * 1024):
                out.write(chunk)
        actual_bytes = tmp.stat().st_size
        if actual_bytes != expected_bytes:
            raise ValueError(f"Downloaded size mismatch for {dest.name}: expected {expected_bytes}, got {actual_bytes}")
        actual_sha = sha256_file(tmp)
        if actual_sha.lower() != expected_sha256.lower():
            raise ValueError(
                f"Downloaded SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual_sha}"
            )
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def main() -> int:
    ap = argparse.ArgumentParser(description="Download and SHA-256 verify MeterRead-VN model weights.")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent, help="Repo root directory")
    ap.add_argument(
        "--only",
        choices=["onnx", "fp32", "int8", "all"],
        default="onnx",
        help="Model set: onnx (FP32), int8 (Static QDQ INT8 mobile), fp32, or all",
    )
    ap.add_argument("--repo", default=DEFAULT_REPO, help="GitHub repository (owner/name)")
    ap.add_argument("--tag", default=DEFAULT_TAG, help="GitHub Release tag")
    ap.add_argument("--verify-only", action="store_true", help="Only verify existing local model files")
    ap.add_argument(
        "--mobile-assets",
        action="store_true",
        help="Copy verified INT8 ONNX models into mobile/assets/models/ for Flutter on-device bundling",
    )
    args = ap.parse_args()

    manifest_path = args.root / "manifest.json"
    if not manifest_path.is_file():
        print(f"ERROR: manifest.json not found at {manifest_path}", file=sys.stderr)
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    def _include(rel: str) -> bool:
        if not rel.startswith("models/"):
            return False
        if args.only == "all":
            return True
        if args.only == "int8":
            return rel.endswith("_int8.onnx")
        return rel.endswith(".onnx") and not rel.endswith("_int8.onnx")

    model_entries = [entry for entry in manifest.get("files", []) if _include(entry["path"])]
    if not model_entries:
        print("ERROR: No matching model entries found in manifest.json", file=sys.stderr)
        return 1

    failed = False
    for entry in model_entries:
        rel_path = entry["path"]
        exp_bytes = int(entry["bytes"])
        exp_sha = str(entry["sha256"])
        ok, reason = verify_entry(args.root, rel_path, exp_bytes, exp_sha)
        if ok:
            print(f"[OK]   {rel_path} ({exp_bytes:,} bytes, sha256 verified)")
            continue
        if args.verify_only:
            print(f"[FAIL] {rel_path}: {reason}", file=sys.stderr)
            failed = True
            continue

        filename = Path(rel_path).name
        url = f"https://github.com/{args.repo}/releases/download/{args.tag}/{filename}"
        print(f"[GET]  {rel_path} <- {url} ({exp_bytes / (1024 * 1024):.1f} MB)...")
        try:
            download_file(url, args.root / rel_path, exp_bytes, exp_sha)
            print(f"[OK]   {rel_path} downloaded & sha256 verified")
        except (urllib.error.URLError, ValueError, OSError) as exc:
            print(f"[FAIL] {rel_path}: {exc}", file=sys.stderr)
            failed = True

    if args.mobile_assets and not failed:
        mobile_dir = args.root / "mobile" / "assets" / "models"
        mobile_dir.mkdir(parents=True, exist_ok=True)
        for name in ("det_unet_v2_320_int8.onnx", "rec_crnn_v2_48x256_int8.onnx"):
            src = args.root / "models" / name
            if src.is_file():
                shutil.copy2(src, mobile_dir / name)
                print(f"[COPY] {src} -> {mobile_dir / name}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
