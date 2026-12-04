@echo off
rem A stand-in for bg-be-gone's Setup, for test-apply-update.ps1: it records
rem its command line as given (%%*, since cmd splits arguments at "="), and
rem exits with the code the test asks for.
rem BGBG_TEST_ARGS: the file to record it in. BGBG_TEST_EXIT: the exit code.
>>"%BGBG_TEST_ARGS%" echo %*
exit /b %BGBG_TEST_EXIT%
