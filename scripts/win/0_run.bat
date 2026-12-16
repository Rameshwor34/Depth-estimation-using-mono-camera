@echo off
cd /d "%~dp0\..\.."
set LOG=docs\hifi\logs\gh_run.txt
echo START %DATE% %TIME% > %LOG%
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\win\deliver.ps1 -Branch hifi/audit-baseline -Title "HiFi 1/9: resume, upload fix, panorama manifest and Phase A audit" -IssueFile scripts\gh_texts\audit.issue.md -PrFile scripts\gh_texts\audit.pr.md >> %LOG% 2>&1
echo EXIT %ERRORLEVEL% %DATE% %TIME% >> %LOG%
