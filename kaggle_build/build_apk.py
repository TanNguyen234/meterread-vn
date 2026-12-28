"""Kaggle CPU builder for MeterRead-VN Field Android arm64 release APK.

Runs 100% off-machine on Kaggle CPU (no GitHub Actions quota, no local Gradle load).
Inputs:
  - Kaggle dataset `foxy0505/meterread-mobile-src` containing `mobile_src.zip`
  - Public GitHub Release v2.0.0 INT8 ONNX models (`det_unet_v2_320_int8.onnx`, `rec_crnn_v2_48x256_int8.onnx`)
Outputs:
  - /kaggle/working/meterread-vn-v2.1.0-arm64.apk
  - /kaggle/working/meterread-vn-v2.1.0-arm64.apk.sha256
  - /kaggle/working/build_summary.json
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

WORK_ROOT = Path("/kaggle/working")
TOOLS_DIR = Path("/tmp/mr_tools")
APP_DIR = Path("/tmp/mr_mobile")
OUT_APK_NAME = "meterread-vn-v2.1.0-arm64.apk"

FLUTTER_URL = "https://storage.googleapis.com/flutter_infra_release/releases/stable/linux/flutter_linux_3.47.1-stable.tar.xz"
CMDLINE_TOOLS_URL = "https://dl.google.com/android/repository/commandlinetools-linux-11076708_latest.zip"
JDK_URL = "https://api.adoptium.net/v3/binary/latest/17/ga/linux/x64/jdk/hotspot/normal/eclipse"

MODELS = [
    (
        "det_unet_v2_320_int8.onnx",
        "https://github.com/TanNguyen234/meterread-vn/releases/download/v2.0.0/det_unet_v2_320_int8.onnx",
        "2aa97f2935eeddbffd8cdf4f7cb7365b3ece3a840a1c1d9ac85de56838fe4495",
    ),
    (
        "rec_crnn_v2_48x256_int8.onnx",
        "https://github.com/TanNguyen234/meterread-vn/releases/download/v2.0.0/rec_crnn_v2_48x256_int8.onnx",
        "cf6d5b23a8cc49f58d5b63044fda875569d20ea7780629797ccc1fa0b1ba7e42",
    ),
]


def run(cmd: list[str] | str, *, cwd: Path | None = None, env: dict | None = None, shell: bool = False) -> str:
    label = cmd if isinstance(cmd, str) else " ".join(cmd)
    print(f"\n>>> {label}", flush=True)
    res = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        shell=shell,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print(res.stdout, flush=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {label}")
    return res.stdout


def download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dst}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "MeterRead-Kaggle-Builder/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r, open(dst, "wb") as f:
        shutil.copyfileobj(r, f)
    print(f"  saved {dst.stat().st_size / 1e6:.2f} MB", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_jdk17() -> Path:
    for candidate in (Path("/usr/lib/jvm/java-17-openjdk-amd64"), Path("/usr/lib/jvm/java-17-temurin")):
        if (candidate / "bin" / "java").exists():
            return candidate
    jdk_tar = TOOLS_DIR / "jdk17.tar.gz"
    download(JDK_URL, jdk_tar)
    jdk_root = TOOLS_DIR / "jdk17"
    jdk_root.mkdir(parents=True, exist_ok=True)
    run(["tar", "-xzf", str(jdk_tar), "-C", str(jdk_root), "--strip-components=1"])
    jdk_tar.unlink(missing_ok=True)
    return jdk_root


def ensure_flutter() -> Path:
    flutter_dir = TOOLS_DIR / "flutter"
    if (flutter_dir / "bin" / "flutter").exists():
        return flutter_dir
    tar_path = TOOLS_DIR / "flutter.tar.xz"
    download(FLUTTER_URL, tar_path)
    run(["tar", "-xf", str(tar_path), "-C", str(TOOLS_DIR)])
    tar_path.unlink(missing_ok=True)
    return flutter_dir


def ensure_android_sdk(java_home: Path) -> Path:
    sdk_root = TOOLS_DIR / "android-sdk"
    cmdline_dir = sdk_root / "cmdline-tools" / "latest"
    if not (cmdline_dir / "bin" / "sdkmanager").exists():
        zip_path = TOOLS_DIR / "cmdline-tools.zip"
        download(CMDLINE_TOOLS_URL, zip_path)
        tmp_extract = TOOLS_DIR / "cmdline_extract"
        tmp_extract.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_extract)
        cmdline_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(tmp_extract / "cmdline-tools"), str(cmdline_dir))
        zip_path.unlink(missing_ok=True)
        shutil.rmtree(tmp_extract, ignore_errors=True)
        for exe in (cmdline_dir / "bin").iterdir():
            exe.chmod(0o755)

    env = os.environ.copy()
    env["JAVA_HOME"] = str(java_home)
    env["ANDROID_HOME"] = str(sdk_root)
    env["ANDROID_SDK_ROOT"] = str(sdk_root)
    env["PATH"] = f"{java_home / 'bin'}:{cmdline_dir / 'bin'}:{env.get('PATH', '')}"

    sdkmanager = str(cmdline_dir / "bin" / "sdkmanager")
    run(f"yes | {sdkmanager} --licenses", env=env, shell=True)
    run(
        [
            sdkmanager,
            "platform-tools",
            "platforms;android-36",
            "build-tools;36.0.0",
        ],
        env=env,
    )
    return sdk_root


def locate_source_zip() -> Path:
    input_root = Path("/kaggle/input")
    matches = list(input_root.rglob("mobile_src.zip"))
    if matches:
        return matches[0]
    # Also support Kaggle auto-unzipped directory containing pubspec.yaml
    for pubspec in input_root.rglob("pubspec.yaml"):
        if (pubspec.parent / "lib" / "main.dart").exists():
            return pubspec.parent
    raise FileNotFoundError(f"Could not find mobile_src.zip or mobile/ source under {input_root}")


def stage_mobile_source(src: Path) -> None:
    if APP_DIR.exists():
        shutil.rmtree(APP_DIR)
    if src.is_dir():
        shutil.copytree(src, APP_DIR)
    else:
        APP_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(src, "r") as zf:
            zf.extractall(APP_DIR)
    # Remove any Windows local.properties copied in error
    (APP_DIR / "android" / "local.properties").unlink(missing_ok=True)
    print(f"Staged mobile source at {APP_DIR}", flush=True)


def fetch_models() -> dict[str, str]:
    models_dir = APP_DIR / "assets" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for name, url, expected_sha in MODELS:
        dst = models_dir / name
        download(url, dst)
        actual = sha256_file(dst)
        hashes[name] = actual
        if actual != expected_sha:
            raise RuntimeError(f"SHA-256 mismatch for {name}: got {actual}, expected {expected_sha}")
        print(f"  SHA-256 verified: {name}", flush=True)
    return hashes


def main() -> None:
    t0 = time.time()
    TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)

    print("=== MeterRead-VN Kaggle CPU APK Builder ===", flush=True)
    java_home = ensure_jdk17()
    flutter_dir = ensure_flutter()
    sdk_root = ensure_android_sdk(java_home)

    src = locate_source_zip()
    stage_mobile_source(src)
    model_hashes = fetch_models()

    # Use conservative Gradle heap for Kaggle CPU container
    gradle_props = APP_DIR / "android" / "gradle.properties"
    if gradle_props.exists():
        txt = gradle_props.read_text(encoding="utf-8")
        txt = txt.replace("-Xmx8G", "-Xmx4G").replace("-XX:MaxMetaspaceSize=4G", "-XX:MaxMetaspaceSize=2G")
        gradle_props.write_text(txt, encoding="utf-8")

    env = os.environ.copy()
    env["JAVA_HOME"] = str(java_home)
    env["ANDROID_HOME"] = str(sdk_root)
    env["ANDROID_SDK_ROOT"] = str(sdk_root)
    env["FLUTTER_SUPPRESS_ANALYTICS"] = "true"
    env["PATH"] = f"{flutter_dir / 'bin'}:{java_home / 'bin'}:{sdk_root / 'cmdline-tools' / 'latest' / 'bin'}:{sdk_root / 'platform-tools'}:{env.get('PATH', '')}"

    run(["git", "config", "--global", "--add", "safe.directory", str(flutter_dir)], env=env)
    run(["flutter", "--version"], cwd=APP_DIR, env=env)
    run(["flutter", "config", "--android-sdk", str(sdk_root)], cwd=APP_DIR, env=env)
    run(["flutter", "pub", "get"], cwd=APP_DIR, env=env)
    run(["flutter", "analyze"], cwd=APP_DIR, env=env)
    run(["flutter", "test"], cwd=APP_DIR, env=env)
    run(["flutter", "build", "apk", "--release", "--target-platform", "android-arm64"], cwd=APP_DIR, env=env)

    built_apk = APP_DIR / "build" / "app" / "outputs" / "flutter-apk" / "app-release.apk"
    if not built_apk.exists():
        raise FileNotFoundError(f"Expected APK not found at {built_apk}")

    out_apk = WORK_ROOT / OUT_APK_NAME
    shutil.copy2(built_apk, out_apk)
    apk_sha = sha256_file(out_apk)
    (WORK_ROOT / f"{OUT_APK_NAME}.sha256").write_text(f"{apk_sha}  {OUT_APK_NAME}\n", encoding="utf-8")

    elapsed = round(time.time() - t0, 1)
    summary = {
        "status": "SUCCESS",
        "apk_name": OUT_APK_NAME,
        "apk_size_bytes": out_apk.stat().st_size,
        "apk_size_mb": round(out_apk.stat().st_size / (1024 * 1024), 2),
        "apk_sha256": apk_sha,
        "model_hashes": model_hashes,
        "elapsed_sec": elapsed,
        "flutter_url": FLUTTER_URL,
    }
    (WORK_ROOT / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== BUILD DONE in {elapsed}s ===\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FATAL BUILD ERROR: {exc}", file=sys.stderr, flush=True)
        raise
