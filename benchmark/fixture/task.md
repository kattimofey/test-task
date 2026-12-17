Repair the task manager across app.py, storage.py and cli.py. Keep existing signatures compatible.
complete must update only exact titles. select must filter correctly even for
done=False. Extend select(tasks, done=None, priority=None) with combined
filters, preserving order and leaving inputs untouched. Valid priorities
are low, normal and high. Reject other filters with ValueError. Missing
priorities mean normal. load should return [] for missing files, add default
priority to legacy records and reject invalid priorities. save should validate
priorities before overwriting, preserve extra fields and round trip Unicode.
Add pytest regressions in test_regression.py and run the suite.

Wire the CLI priority filter into the existing list command. For example,
python cli.py tasks.json list --status open --priority high
must print a JSON list matching both filters, without modifying the file.
Keep the complete command working on legacy files. Verify that completing
one task preserves unrelated tasks, priorities and custom fields. Report
the commands you used and any outstanding failures.
