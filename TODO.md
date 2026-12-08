Once it finishes, read the new job’s comparison:

jq '{staging_seconds: .staging.elapsed_seconds, comparison}' \
  "runs/benchmarks/live_training_${job%%;*}/report.json"