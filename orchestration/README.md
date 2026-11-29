# Global orchestration

The [portable skill](global-orchestration/SKILL.md) defines the Sol, Terra, Luna and Astra project roles. Its deterministic policy produces eligibility decisions for supported hosts. For Claude-native traffic, the existing [model routing policy](../MODEL-ROUTING-POLICY.md) and [HQ orchestrator](../ORCHESTRATION.md) continue to control provider dispatch.

Run these checks from `orchestration/global-orchestration` using Node 22 and Python 3.12 or later:

```sh
node --test scripts/allowance.test.mjs scripts/router.test.mjs
python3 -B scripts/install_test.py
python3 -B scripts/install.py
```

Tests use simulated capabilities, allowances and temporary home directories. The review workflow runs the same two test suites on Ubuntu and Windows without provider credentials. A test pass confirms policy decisions and the installer behavior. Verify client discovery, account-specific model availability and a synthetic provider round trip independently.

Review the installer preview and follow the [integration guide](global-orchestration/references/integration.md) to install the user skill. On a server, verify the service account, active checkout, provider route and rollback plan before applying to the real home. Skills may also be staged in an isolated directory for review. The installer preserves client model defaults, since model availability depends on the account and interface.
