param(
    [switch]$ForcePartial,
    [switch]$Force
)

$ErrorActionPreference = "Continue"

$LocalOut = "C:\Users\prani\Documents\01_University\Project\BKK-Pulse\_drive_analysis\colab_drive\colab_v3_outputs"
$SuiteDir = "C:\Users\prani\Documents\01_University\Project\BKK-Pulse\_drive_analysis\colab_drive\bkk_pulse_v3_colab_suite"
$DoneMarker = Join-Path $LocalOut ".synced_done"
$DriveOutRemote = "gdrive:BKK-Pulse/Colab/V3/Outputs"
$ProjectRemote = "gdrive:BKK-Pulse/V3_Final_Deliverables"
$VenvPy = "C:\Users\prani\Documents\01_University\Project\BKK-Pulse\BKK-Pulse-rebuild\.venv\Scripts\python.exe"
$ImportPy = Join-Path $SuiteDir "import_colab_v3_to_review.py"
$TaskName = "BKKPulseV3AutoSync"

if ((Test-Path $DoneMarker) -and -not $ForcePartial -and -not $Force) {
    exit 0
}

New-Item -ItemType Directory -Force -Path $LocalOut | Out-Null

$lsOut = & rclone lsf "$DriveOutRemote/DONE_V3.json" 2>$null
$doneExists = (($lsOut | Out-String) -match "DONE_V3\.json")

if (-not $doneExists -and -not $ForcePartial -and -not $Force) {
    exit 0
}

Write-Output "[SYNC] Downloading V3 outputs from $DriveOutRemote -> $LocalOut ..."
& rclone copy $DriveOutRemote $LocalOut --exclude "checkpoints/**"
if ($LASTEXITCODE -ne 0) {
    Write-Error "rclone copy failed with exit code $LASTEXITCODE"
    exit $LASTEXITCODE
}

$v3PqSub = Join-Path $LocalOut "track_b_distill_student\final_v3_outputs\vehicle_counts_v3.parquet"
$v3PqFb = Join-Path $LocalOut "track_a_v3_contract\vehicle_counts_v3.parquet"
$v3PqTop = Join-Path $LocalOut "vehicle_counts_v3.parquet"
if (-not (Test-Path $v3PqSub) -and -not (Test-Path $v3PqFb) -and -not (Test-Path $v3PqTop)) {
    & rclone copyto "$ProjectRemote/vehicle_counts_v3.parquet" $v3PqTop 2>$null | Out-Null
}
if ((Test-Path $v3PqSub) -and -not (Test-Path $v3PqTop)) {
    Copy-Item $v3PqSub $v3PqTop -Force
} elseif ((Test-Path $v3PqFb) -and -not (Test-Path $v3PqTop)) {
    Copy-Item $v3PqFb $v3PqTop -Force
}

$issuesSub = Join-Path $LocalOut "track_a_verify_60k\full_60029_all_issues_list.csv"
$issuesTop = Join-Path $LocalOut "full_60029_all_issues_list.csv"
if (-not (Test-Path $issuesSub) -and -not (Test-Path $issuesTop)) {
    & rclone copyto "$ProjectRemote/full_60029_all_issues_list.csv" $issuesTop 2>$null | Out-Null
}
if ((Test-Path $issuesSub) -and -not (Test-Path $issuesTop)) {
    Copy-Item $issuesSub $issuesTop -Force
}

$diffPq = Join-Path $LocalOut "track_a_verify_60k\full_60029_verification_diff.parquet"
if ((Test-Path $diffPq) -and (Test-Path $VenvPy) -and (Test-Path $ImportPy)) {
    Write-Output "[SYNC] Updating local vehicle-review database via import_colab_v3_to_review.py ..."
    & $VenvPy $ImportPy --diff-parquet $diffPq
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "import_colab_v3_to_review.py exited with code $LASTEXITCODE"
    }
}

$localDoneJson = Join-Path $LocalOut "DONE_V3.json"
if ($doneExists -and (Test-Path $localDoneJson)) {
    $stamp = (Get-Date).ToUniversalTime().ToString("o")
    Set-Content -Path $DoneMarker -Value "synced_utc=$stamp`nsource=$DriveOutRemote" -Encoding UTF8
    try {
        Disable-ScheduledTask -TaskName $TaskName -ErrorAction Stop | Out-Null
        Write-Output "[SYNC] Disabled scheduled task '$TaskName'."
    } catch {
        & schtasks /Change /TN $TaskName /Disable 2>$null | Out-Null
    }
    Write-Output "[SYNC] Completed full V3 sync -> $LocalOut"
} else {
    Write-Output "[SYNC] Partial sync finished -> $LocalOut (DONE_V3.json not yet present on Drive)."
}
exit 0
