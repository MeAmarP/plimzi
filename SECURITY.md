# Security reporting

Plimzi is pre-alpha. There is no supported release line or response-time
commitment. Private vulnerability reporting was disabled when this policy
was drafted. A monitored private contact is required before public release.

Keep sensitive input files, crash artifacts and reproduction details out
of public issues, logs and pull requests. If the repository Security tab
offers a private reporting form, use it. Otherwise ask the repository
owner for a confidential channel without disclosing technical details.
Include the affected revision, platform, enabled features and observed
impact in the private report. Remove personal information first.

For development checks, see the [bounded reader harness](fuzz/README.md)
and [native boundary review](docs/ffi.md). Input and raster budgets have
separate scopes. They do not bound all decoder or external runtime memory.
