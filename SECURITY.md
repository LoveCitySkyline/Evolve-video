# Security

Do not post credentials, private storage links, source videos or personal data
in a public issue. For sensitive reports, use GitHub's private vulnerability
reporting interface if enabled, or contact the repository owner privately.
Do not put a token in an issue when private reporting is unavailable.

Treat external tool manifests and model-produced commands as untrusted. Review
them before execution. The offline paper CLI does not execute model-produced
code or submit paid requests. Historical open-world runners can execute tools;
use them only in an isolated environment with least-privilege credentials.

This release does not distribute model checkpoints or automatically manage
cloud instances. Verify provider terms, access and costs before live inference.
