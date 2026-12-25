# Security reporting

Use [GitHub private vulnerability reporting](https://github.com/MeAmarP/plimzi/security/advisories/new)
for security issues in any of the 15 Rust crates. [@MeAmarP](https://github.com/MeAmarP)
monitors these reports. Plimzi is preparing its first alpha and has no
supported release line or response-time commitment.

Keep sensitive input files, crash artifacts and reproduction details out
of public issues, logs and pull requests. If the form is unavailable, ask
the repository owner for a confidential channel without disclosing technical details.
Include the affected revision, platform, enabled features and observed
impact in the private report. Remove personal information first.

For development checks, see the [bounded reader harness](fuzz/README.md)
and [native boundary review](docs/ffi.md). Input and raster budgets have
separate scopes. They do not bound all decoder or external runtime memory.
