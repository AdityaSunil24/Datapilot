# Security model and limits
* No LLM-generated Python is ever executed; the LLM only emits a JSON plan over an op allowlist.
* SQL: sqlglot structural validation (single SELECT), SQLite authorizer, function allowlist, row cap, progress-handler timeout. 66 test cases in `tests/unit/test_security.py`.
* Worker subprocess: wall-clock timeout, RLIMIT_AS memory cap, sockets blocked, scrubbed environment.
* Uploads: size/row limits, safe-path resolution, malformed-row accounting. Reports HTML-escape all data-derived text.
* Credentials stripped from stored config (`public_dict`).
**Not a hardened sandbox.** The worker is process isolation, not a container/seccomp jail; a malicious dataset exploiting a bug in pandas/scipy/matplotlib parsing is out of scope. Run untrusted data in a container. No authentication or multi-user isolation in the Streamlit app.

## DuckDB engine
The connection is locked after the view is created: enable_external_access=false, allowed_paths = the one dataset/cache file, a private spill directory, lock_configuration=true (tested: reading other files, COPY, INSTALL, ATTACH and changing settings all fail). RLIMIT_AS is not applied to DuckDB workers (it reserves large virtual address space); DuckDB's memory_limit (= worker_memory_mb) bounds memory instead. Users cannot send SQL to DuckDB; only allowlisted operations generate it, with values passed as parameters and identifiers quoted.
