# setup_project.ps1
# Creates the initial directory structure for skydiving-ai

$dirs = @(
    "configs",
    "src",
    "src/common",
    "src/detection",
    "src/rotation",
    "src/tools",
    "scripts",
    "results",
    "thesis",
    "thesis/figures",
    "docs"
)

foreach ($dir in $dirs) {
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
    Write-Host "Created: $dir"
}

# Create __init__.py files for Python package
$initFiles = @(
    "src/__init__.py",
    "src/common/__init__.py",
    "src/detection/__init__.py",
    "src/rotation/__init__.py",
    "src/tools/__init__.py"
)

foreach ($f in $initFiles) {
    if (-not (Test-Path $f)) {
        New-Item -ItemType File -Path $f -Force | Out-Null
        Write-Host "Created: $f"
    }
}

Write-Host ""
Write-Host "Project structure created. Next steps:"
Write-Host "  1. python -m venv .venv"
Write-Host "  2. .venv\Scripts\activate"
Write-Host "  3. pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128"
Write-Host "  4. pip install -r requirements.txt"
Write-Host "  5. git init && git add -A && git commit -m 'Initial project structure'"
