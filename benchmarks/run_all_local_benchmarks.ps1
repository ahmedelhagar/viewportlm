$ErrorActionPreference = "Continue"
$exe = "e:\ViewPort-LM\bin\viewport-lm.exe"
$logDir = "e:\ViewPort-LM\benchmarks\raw_logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

function Run-Profile-Bench($profShort, $gpuId, $isDual, $doPpl) {
    Write-Host "=== MEASURING PROFILE: $profShort (GPU=$gpuId, dual=$isDual) ==="
    $outFile = "$logDir\bench_${profShort}.txt"
    $errFile = "$logDir\bench_${profShort}_err.txt"
    $argsList = @("bench", "--profile", $profShort, "--max-tokens", "64")
    if (-not $isDual) { $argsList += @("--gpu", "$gpuId") }
    $p = Start-Process -FilePath $exe -ArgumentList $argsList -PassThru -NoNewWindow -RedirectStandardOutput $outFile -RedirectStandardError $errFile
    $maxV0 = 0; $maxV1 = 0; $steadyR = 0; $samples = 0
    while (-not $p.HasExited) {
        Start-Sleep -Milliseconds 300
        try {
            $v1 = [int]((nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits).Trim())
            if ($v1 -gt $maxV1) { $maxV1 = $v1 }
            if ($isDual) {
                $v0 = [int]((nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits).Trim())
                if ($v0 -gt $maxV0) { $maxV0 = $v0 }
            }
            $pr = Get-Process -Id $p.Id -ErrorAction SilentlyContinue
            if ($pr) {
                $r = [math]::Round($pr.WorkingSet64 / 1MB, 1)
                $samples++
                if ($samples -gt 4) { $steadyR = $r }
            }
        } catch {}
    }
    $txt = Get-Content $outFile -Raw
    Write-Host "HW[$profShort]: GPU1_MIB=$maxV1 GPU0_MIB=$maxV0 RAM_MIB=$steadyR"
    ($txt -split "`n") | Where-Object { $_ -match "BENCH_METRICS|Hit-Rate|Live Memory|Loaded ALL" } | ForEach-Object { Write-Host "  $_" }
    $err = Get-Content $errFile -Raw
    if ($err) { Write-Host "  ERR: $err" }

    if ($doPpl) {
        $pplOut = "$logDir\ppl_${profShort}.txt"
        $pArgs = @("ppl", "--profile", $profShort)
        if (-not $isDual) { $pArgs += @("--gpu", "$gpuId") }
        & $exe @pArgs | Tee-Object -FilePath $pplOut | Where-Object { $_ -match "PPL:|EXACT PPL|Live Memory" } | ForEach-Object { Write-Host "  PPL[$profShort]: $_" }
    }
}

# 1. Measure ALL 11 VRAM Tiers on clean 0 MiB GPU 1 (and 2xGPU for 32gb-dual)!
Run-Profile-Bench "2gb"        1 $false $true
Run-Profile-Bench "3gb"        1 $false $false
Run-Profile-Bench "4gb"        1 $false $false
Run-Profile-Bench "5gb"        1 $false $true
Run-Profile-Bench "6gb"        1 $false $false
Run-Profile-Bench "8gb"        1 $false $false
Run-Profile-Bench "10gb"       1 $false $false
Run-Profile-Bench "12gb"       1 $false $false
Run-Profile-Bench "16gb"       1 $false $true
Run-Profile-Bench "16gb-turbo" 1 $false $true
Run-Profile-Bench "32gb-dual"  0 $true  $true

# 2. Measure 4 Core Market Tiers (+ 32GB Dual) on REAL 1M Context Unrelated-Files + Multi-Needle Stress Test!
foreach ($tier in @("3gb", "6gb", "8gb", "16gb", "32gb-dual")) {
    Write-Host "=== 1M CONTEXT STRESS TEST: $tier (4K / 32K / 128K / 1M) ==="
    $sOut = "$logDir\stress1m_${tier}.txt"
    $sArgs = @("stress-1m", "--profile", $tier, "--contexts", "4096,32768,131072,1048576")
    if ($tier -ne "32gb-dual") { $sArgs += @("--gpu", "1") }
    & $exe @sArgs | Tee-Object -FilePath $sOut | Where-Object { $_ -match "STRESS_RESULT|Prefilled|Answer Preview" } | ForEach-Object { Write-Host "  $_" }
    # Clean up multi-GB sidecar after measuring so disk stays tidy!
    Remove-Item -Recurse -Force "e:\ViewPort-LM\kv_sidecar_*" -ErrorAction SilentlyContinue
}
Write-Host "=== ALL LOCAL BENCHMARKS COMPLETE ==="
