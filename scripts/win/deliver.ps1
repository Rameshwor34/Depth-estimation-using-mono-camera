# Push one hifi branch to the personal repo, open an issue and a PR that closes it,
# merge the PR with a merge commit, then fast-forward local main.
param([string]$Branch, [string]$Title, [string]$IssueFile, [string]$PrFile)
$ErrorActionPreference = "Stop"
$Repo = "Rameshwor34/Depth-estimation-using-mono-camera"
git push mine "${Branch}:${Branch}"
$issueUrl = gh issue create -R $Repo --title $Title --body-file $IssueFile
$issueNum = ($issueUrl -split "/")[-1]
$prBody = (Get-Content $PrFile -Raw) -replace "ISSUE_NUMBER", $issueNum
$tmp = New-TemporaryFile; Set-Content $tmp $prBody -Encoding utf8
$prUrl = gh pr create -R $Repo --base main --head $Branch --title $Title --body-file $tmp
$prNum = ($prUrl -split "/")[-1]
gh pr merge $prNum -R $Repo --merge --subject "Merge pull request #$prNum from $Branch"
git fetch mine
git merge-base --is-ancestor main mine/main; if ($LASTEXITCODE -eq 0) { git branch -f main mine/main }
$hash = git rev-parse --short mine/main
"$Branch issue=#$issueNum pr=#$prNum main=$hash" | Tee-Object -Append docs\hifi\logs\gh_delivery.txt
