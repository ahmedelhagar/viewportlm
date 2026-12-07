$edge = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
if (-not (Test-Path $edge)) { $edge = "C:\Program Files\Microsoft\Edge\Application\msedge.exe" }
$html = "file:///e:/ViewPort-LM/paper/ViewPort_LM_Preprint.html"
$pdf  = "e:\ViewPort-LM\paper\ViewPort_LM_Preprint.pdf"
& $edge --headless --disable-gpu --no-pdf-header-footer --print-to-pdf="$pdf" "$html"
Start-Sleep -Seconds 2
$hPdf = (Get-FileHash $pdf -Algorithm SHA256).Hash
$hTex = (Get-FileHash "e:\ViewPort-LM\paper\ViewPort_LM_Preprint.tex" -Algorithm SHA256).Hash
$hCu  = (Get-FileHash "e:\ViewPort-LM\cuda\q4geo_kernels.cu" -Algorithm SHA256).Hash
$hMod = (Get-FileHash "e:\ViewPort-LM\src\model.rs" -Algorithm SHA256).Hash
$hBim = (Get-FileHash "e:\ViewPort-LM\src\bim_viewport.rs" -Algorithm SHA256).Hash
$hBvh = (Get-FileHash "e:\ViewPort-LM\src\multitenant_bvh.rs" -Algorithm SHA256).Hash
$utc  = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
$proof = @"
ViewPort-LM v1.0 Cryptographic Priority & Authorship Fingerprint
Generated UTC: $utc
========================================================================
ViewPort_LM_Preprint.pdf  SHA256: $hPdf
ViewPort_LM_Preprint.tex  SHA256: $hTex
cuda/q4geo_kernels.cu     SHA256: $hCu
src/model.rs              SHA256: $hMod
src/bim_viewport.rs       SHA256: $hBim
src/multitenant_bvh.rs    SHA256: $hBvh
========================================================================
Upload ViewPort_LM_Preprint.pdf to Zenodo.org (CERN DOI) & OSF Preprints,
and optionally anchor this SHA256 file on https://opentimestamps.org (Bitcoin).
"@
Set-Content -Path "e:\ViewPort-LM\paper\SHA256_PROOF.txt" -Value $proof -Encoding UTF8
Write-Host $proof
Get-Item $pdf | Select-Object Name, Length
