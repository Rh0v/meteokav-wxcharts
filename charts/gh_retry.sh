# charts/gh_retry.sh - sourced by the workflow (model.yml) before its GitHub release calls (2026-12-15).
# WHY: GitHub's secondary rate limit refuses bursts of release uploads / deletions with HTTP 403 / 429 and "wait a
# minute" (80 content-creating requests a minute, 500 an hour); the 2026-12-10 Met Office publish failed on it.
# gh_retry CMD... runs CMD and, when it fails, tries again after 1, 2, 4 and 8 minutes (5 tries, ~15 min in all).
GH_RETRY_TRIES=5

gh_retry() {
  local n=0
  until "$@"; do
    n=$((n + 1))
    if [ "$n" -ge "$GH_RETRY_TRIES" ]; then echo "::warning::gave up after $n tries: $*"; return 1; fi
    echo "::warning::try $n failed: $* - again in $((60 << (n - 1))) s"
    sleep $((60 << (n - 1)))
  done
}
