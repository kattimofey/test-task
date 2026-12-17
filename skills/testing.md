# Design regression tests and verify changes

Use the existing test framework. Test observable behavior through the public
API. Include an ordinary example, a boundary case and invalid input. Check
that a failed write preserves the previous data. Use temporary directories
for file tests. Run focused tests followed by the full suite. Keep original
assertions intact and distinguish failures from tests that did not run.
