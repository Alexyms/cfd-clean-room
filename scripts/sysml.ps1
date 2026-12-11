param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ArgsList
)
# Windows wrapper for the SysML v2 toolchain (ADR-019 C): runs
# scripts/sysml_tool.py inside WSL Ubuntu-24.04, where the Pilot kernel and its
# environment live. Nothing leaves the machine: the tool refuses a model that
# holds a repository magic or a URL.
#
#   .\scripts\sysml.ps1 all
#
# The repository's path is resolved by wslpath and the arguments are passed on
# as they are, with no `bash -lc` text to quote.
$repoWin = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$repoFwd = $repoWin -replace '\\', '/'
$repoWsl = (wsl -d Ubuntu-24.04 -- wslpath -a $repoFwd)
if ($LASTEXITCODE -ne 0 -or -not $repoWsl) {
    Write-Error "Failed to resolve the WSL path of $repoWin"
    exit 1
}
$repoWsl = ($repoWsl | Out-String).Trim()
wsl -d Ubuntu-24.04 -- bash "$repoWsl/scripts/sysml_wsl.sh" @ArgsList
exit $LASTEXITCODE
