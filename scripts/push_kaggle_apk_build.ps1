$ErrorActionPreference = 'Stop'
$env:KAGGLE_CONFIG_DIR = 'D:\Download'
$kaggle = 'D:\Download\Kaggle\.venv\Scripts\kaggle.exe'
$root = 'D:\Download\MeterRead'
$stage = Join-Path $root 'scratch\kaggle_mobile_ds'

if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
New-Item -ItemType Directory -Path $stage -Force | Out-Null

$zipPath = Join-Path $stage 'mobile_src.zip'
$py = Join-Path $root '.venv\Scripts\python.exe'
@'
import pathlib, zipfile

root = pathlib.Path(r"D:\Download\MeterRead\mobile")
out_zip = pathlib.Path(r"D:\Download\MeterRead\scratch\kaggle_mobile_ds\mobile_src.zip")
skip_dirs = {"build", ".dart_tool", ".gradle", ".kotlin", "windows", "linux", "macos", "web", "ios"}
skip_rel = {pathlib.Path("assets/models"), pathlib.Path("android/local.properties")}

with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in skip_dirs for part in rel.parts):
            continue
        if any(rel == s or s in rel.parents for s in skip_rel):
            continue
        zf.write(p, rel.as_posix())
print(f"Packed {out_zip} ({out_zip.stat().st_size / 1024:.1f} KB)")
'@ | & $py -

$metaJson = @'
{
  "title": "MeterRead-VN Mobile Source",
  "id": "foxy0505/meterread-mobile-src",
  "licenses": [{"name": "MIT"}]
}
'@
[System.IO.File]::WriteAllText((Join-Path $stage 'dataset-metadata.json'), $metaJson, [System.Text.UTF8Encoding]::new($false))

# Try creating new dataset version; if dataset doesn't exist yet, create it
$exists = $true
try {
  & $kaggle datasets status foxy0505/meterread-mobile-src | Out-Null
} catch {
  $exists = $false
}

if ($LASTEXITCODE -ne 0 -or -not $exists) {
  & $kaggle datasets create -p $stage --dir-mode zip
} else {
  & $kaggle datasets version -p $stage -m "Update mobile source for live camera APK build" --dir-mode zip
}
if ($LASTEXITCODE -ne 0) { throw "Failed to upload mobile source dataset" }

Start-Sleep -Seconds 15
& $kaggle kernels push -p (Join-Path $root 'kaggle_build')
if ($LASTEXITCODE -ne 0) { throw "Failed to push Kaggle APK builder kernel" }
Write-Host "Kernel pushed! Check status: kaggle kernels status foxy0505/meterread-vn-apk-builder"
