# Install the Reverse Acapella skill across Antigravity/Gemini, Claude Code, Codex, and .agents
$ErrorActionPreference = "Stop"
$src = Join-Path $PSScriptRoot "skills\reverse-acapella\SKILL.md"
$targets = @(
    (Join-Path $HOME ".gemini\config\skills\reverse-acapella"),
    (Join-Path $HOME ".claude\skills\reverse-acapella"),
    (Join-Path $HOME ".codex\skills\reverse-acapella"),
    (Join-Path $HOME ".agents\skills\reverse-acapella")
)
foreach ($t in $targets) {
    New-Item -ItemType Directory -Force -Path $t | Out-Null
    Copy-Item -LiteralPath $src -Destination (Join-Path $t "SKILL.md") -Force
    Write-Host "Installed skill -> $t\SKILL.md"
}
