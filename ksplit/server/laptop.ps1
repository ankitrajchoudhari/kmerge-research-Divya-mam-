# Windows laptop side: picks the adapters out of the Kaggle zips, copies them to the server and starts the run there.
# Set first:  $server = "user@host"; $base = "folder on the server"; $folder = "folder with the zips"; $gpu = 1
function Start-ServerRun {
$ErrorActionPreference = "Stop"
if (-not $server -or -not $base) { Write-Host "STOP: set `$server and `$base first"; return }
$here = $folder
if (-not (Test-Path $here)) { Write-Host "STOP: folder not found: $here"; return }
Set-Location $here
$have = @(Get-ChildItem (Join-Path $here "sources/kmerge-ksplit-i-c") -Recurse -Filter *.pt -ErrorAction SilentlyContinue).Count
if ($have -ne 48) {
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zips = @(Get-ChildItem -Path $here -Filter *.zip)
if ($zips.Count -eq 0) { Write-Host "No zip file found in $here"; return }
$done = @{}
foreach ($z in $zips) {
    Write-Host "Reading $($z.Name) ..."
    try { $zip = [System.IO.Compression.ZipFile]::OpenRead($z.FullName) }
    catch { Write-Host "  cannot be opened: the download is not complete. Download it again."; continue }
    try {
        $names = @($zip.Entries | ForEach-Object { $_.FullName.Replace("\", "/") })
        if (@($names -match "adapters/Llama.*tr800.*\.pt$").Count -ge 36) { $run = "kmerge-ksplit-i-l"; $want = "adapters/Llama[^/]*tr800[^/]*/seed[^/]*\.pt$"; $need = 36 }
        elseif (@($names -match "adapters/Qwen.*tr800.*/seed10_.*\.pt$").Count -ge 12) { $run = "kmerge-ksplit-i-c"; $want = "adapters/Qwen[^/]*tr800[^/]*/seed[^/]*\.pt$"; $need = 48 }
        else { Write-Host "  not needed, skipped"; continue }
        $n = 0
        foreach ($e in $zip.Entries) {
            $p = $e.FullName.Replace("\", "/")
            $i = $p.IndexOf("kmerge_real/")
            if ($i -lt 0) { continue }
            if (($p -notmatch $want) -and ($p -notmatch "/data/tasks_tr800-te150\.json$")) { continue }
            $out = Join-Path (Join-Path (Join-Path $here "sources") $run) $p.Substring($i)
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $out) | Out-Null
            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, $out, $true)
            if ($p.EndsWith(".pt")) { $n++ }
        }
        Write-Host "  $run : $n of $need adapters ready"
        $done[$run] = ($n -eq $need)
    } finally { $zip.Dispose() }
}
Write-Host ""
if ($done["kmerge-ksplit-i-c"]) { Write-Host "Qwen files: READY" } else { Write-Host "Qwen files: MISSING (download kmerge-ksplit-i-c)" }
if ($done["kmerge-ksplit-i-l"]) { Write-Host "Llama files: READY" } else { Write-Host "Llama files: not here (only needed for the Llama runs)" }
$src = Join-Path $here "sources"
if (Test-Path $src) {
    $mb = [math]::Round((Get-ChildItem $src -Recurse -File | Measure-Object Length -Sum).Sum / 1MB)
    Write-Host "Folder to copy to the server: $src ($mb MB)"
}
}
$n = @(Get-ChildItem (Join-Path $here "sources/kmerge-ksplit-i-c") -Recurse -Filter *.pt -ErrorAction SilentlyContinue).Count
if ($n -ne 48) { Write-Host "STOP: only $n of 48 files are ready. The kmerge-ksplit-i-c zip has to be in $here"; return }
$dirs = @(Get-ChildItem (Join-Path $here "sources") -Directory | ForEach-Object { "sources/" + $_.Name })
Write-Host ""; Write-Host "1 of 2: copying to the server. Type the SERVER password (nothing shows while you type)."
scp -r $dirs "${server}:$base/sources/"
if ($LASTEXITCODE -ne 0) { Write-Host "STOP: the copy did not finish"; return }
Write-Host ""; Write-Host "2 of 2: check run and start. Type the same password again."
ssh $server "cd $base && git -C repo pull -q && KM_GPUS=$gpu bash repo/ksplit/server/auto.sh"
}
Start-ServerRun
