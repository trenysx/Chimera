$files = Get-ChildItem "hub\assets\sakura_*.jpg"
foreach ($f in $files) {
  $img = [System.Drawing.Image]::FromFile((Resolve-Path $f).Path)
  Write-Host ($f.Name + " " + $img.Width + "x" + $img.Height)
}
