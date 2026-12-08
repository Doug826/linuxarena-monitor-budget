#!/bin/bash
# Streams all ten shards (about 17 GB) four at a time; resumable via .done markers.
cd "$(dirname "$0")"
printf "%s\n" file_indexing model_registry shared_dotfiles auto_workflow media_processing clinical_trial slack_clone tiktok user_tracking web_scraping | \
  xargs -P 4 -I{} bash -c 'for t in 1 2 3; do python3 -I extract_shards.py data_untrusted/shards {} && break; echo "{} retry $t"; done'
echo EXTRACT_DONE
