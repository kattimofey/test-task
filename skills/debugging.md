# Trace a failing case to its cause

Reproduce the failure on the smallest relevant input. Write down observed
and expected results. Follow the input from the public entry point through
validation and persistence. Compare the first divergent value with a passing
case before editing. Make a focused fix, rerun the reproduction and check
nearby edge cases. Report remaining failures with the failing command.
