#!/usr/bin/env bash
# The alarm clock for the morning clips. GitHub starts this repo's scheduled runs 5-20 hours late, but the chat
# recorder is always running, so it keeps this script going in the background: at 00:20 UTC (05:50 in India) it
# starts the clipper, unless today's run is already there. When that moment falls between two recorder runs, the
# next one catches up (until noon UTC).
# To try it without starting anything:  ALARM_NOW=0030 ALARM_DRY=1 bash .github/alarm.sh
while true; do
  now=${ALARM_NOW:-$(date -u +%H%M)}
  if [[ ! $now < 0020 && $now < 1200 ]]; then
    runs=$(gh run list --repo "$GITHUB_REPOSITORY" --workflow clipper.yml --created ">=$(date -u +%F)" --json databaseId --jq length)
    echo "$(date -u +'%F %T') clipper runs today: ${runs:-unknown}"
    if [ "$runs" = 0 ]; then
      ${ALARM_DRY:+echo would run:} gh workflow run clipper.yml --repo "$GITHUB_REPOSITORY" --ref main && exit 0
    elif [ -n "$runs" ]; then
      exit 0
    fi
    [ -n "$ALARM_NOW" ] || sleep 600
  fi
  [ -n "$ALARM_NOW" ] && exit 1
  sleep 60
done
