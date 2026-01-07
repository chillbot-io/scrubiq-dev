# collect-readmes.ps1
# Finds all README files recursively, renames with modified date, copies to current directory

$destination = Get-Location

Get-ChildItem -Path . -Recurse -File | Where-Object { $_.Name -match '^readme' } | ForEach-Object {
    $modDate = $_.LastWriteTime.ToString("yyyy-MM-dd_HHmmss")
    $ext = $_.Extension
    $newName = "README_${modDate}${ext}"
    
    # Handle duplicates (same timestamp)
    $counter = 1
    while (Test-Path (Join-Path $destination $newName)) {
        $newName = "README_${modDate}_${counter}${ext}"
        $counter++
    }
    
    Copy-Item $_.FullName -Destination (Join-Path $destination $newName)
    Write-Host "Copied: $($_.FullName) -> $newName"
}