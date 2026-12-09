$ErrorActionPreference = 'Stop'

$image = if ($env:COLAB_CLI_IMAGE) { $env:COLAB_CLI_IMAGE } else { 'colab-cli' }
$root = (git rev-parse --show-toplevel 2>$null)
if (-not $root) { $root = (Get-Location).Path }
$root = (Resolve-Path $root).Path
$here = (Get-Location).Path
$rel = [IO.Path]::GetRelativePath($root, $here) -replace '\\', '/'
if ($rel.StartsWith('..')) {
    Write-Error 'colab: run from inside the repo (container only sees the repo)'
    exit 2
}

$ttyFlags = if ([Console]::IsInputRedirected -or [Console]::IsOutputRedirected) { @('-i') } else { @('-it') }

$dockerArgs = @('run', '--rm') + $ttyFlags + @(
    '-v', "${root}:/workspace", '-w', "/workspace/$rel",
    '-v', 'colab-cli-keyring:/root/.local/share/python_keyring',
    '-v', 'colab-cli-config:/root/.config/colab-cli',
    $image
) + $args

if ($MyInvocation.ExpectingInput) { $input | & docker @dockerArgs } else { & docker @dockerArgs }
exit $LASTEXITCODE
