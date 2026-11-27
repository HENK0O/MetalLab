# Architecture

A single user-launched Python agent owns each workspace. FastAPI serves the locally built React UI and the same versioned API used by the CLI. Keeping scheduling inside the agent lets research continue after a browser tab closes. An exclusive workspace lock and one measurement worker serialize accelerator access.

SQLite in WAL mode stores input identities, plans, ordered events and results. A separate managed artifact directory holds content-addressed files. Monotonic elapsed time measures live operations. UTC wall timestamps preserve the audit trail across restarts.

The controller distinguishes job execution state from scientific verdict. A completed experiment may fail validation or remain inconclusive. Trusted baseline runners accept typed adapter settings, while proposed source requires a separately verified execution boundary.

The public repository contains source and generated synthetic examples only. Workspaces, registered inputs and raw local observations stay on the machine unless the maintainer explicitly exports a report.
