# Dedicated native source worker

Trusted registered-engine runs and configuration recipes execute with the local user's permissions. Imported source diffs can be reviewed and exported on any supported installation. Building and running an edited engine requires a dedicated local worker. The shipped reference protocol targets Apple Silicon macOS and uses the system sandbox launcher. A physical installation of this worker has **not passed release acceptance**. Every source dispatch runs its own verification and remains unavailable when a required control fails.

## Administrator enrollment

Use a dedicated test Mac or an explicitly approved local installation. Enrollment changes macOS account policy and storage. Perform it manually as the machine administrator after reviewing the broker source.

1. Create the dedicated non-login account `_metallab_worker` with a private primary group, empty home and shell `/usr/bin/false` or `/usr/sbin/nologin`. Give this account no interactive sessions, credentials or administrative rights. Reserve the UID exclusively for one worker process tree. Give the enrolled controller membership in the worker group for controlled input staging.
2. Mount a separate bounded image or volume at `/Volumes/MetalLabWorker` with ownership enabled. Its reported logical capacity must fit the configured hard cap, at most 64 GiB. Configure the mount root with the worker group, sticky restricted group access and group inheritance. Staging directories must inherit that group. Grant the controller inherited rights to remove children created under job scratch directories. Keep at least 64 MiB free. A quota that reports the parent filesystem's full capacity fails verification.
3. Install the exact distributed `src/metallab/science/worker_broker.py` as the root-owned executable `/Library/PrivilegedHelperTools/org.metallab.worker-v1` with mode 0755. Parent directories must be protected against writes by other accounts. The controller compares the installed file's SHA-256 with its packaged copy. The broker uses the system Python from Command Line Tools in isolated mode. Install that toolchain as an explicit setup step.
4. Install `/Library/Application Support/MetalLabWorker/policy-v1.json` and an empty `lease` file in the same directory. Set root ownership and mode 0644 for both and mode 0755 on their directory. A host policy binds a single controller UID, finite volume size, model aliases and contract aliases. Provision the selected offline toolchain, model and independent validation harness read-only to the worker. Review every enrolled absolute executable, readable directory and argv template. Keep them narrowly scoped to the experiment and free of credentials.
5. Use the system sudo policy editor to allow only the enrolled controller account to launch the fixed broker with no arguments as `_metallab_worker`. Passwordless noninteractive launch of this one entry point is required. Select the correct controller account in place of the example name.

```text
controller_account ALL=(_metallab_worker) NOPASSWD: /Library/PrivilegedHelperTools/org.metallab.worker-v1 ""
```

Example policy with illustrative site-owned paths follows. Replace the controller UID, enrolled model, build driver and measurement harness with your verified local inputs. The toolchain must provide those executable files.

```json
{
  "protocol": 1,
  "controller_uid": 501,
  "scratch_bytes": 8589934592,
  "models": {"approved-model": "/Library/MetalLabWorker/Models/approved-model"},
  "contracts": {
    "text-smoke-v1": {
      "source_roots": ["mlx_lm", "pyproject.toml", "README.md", "LICENSE"],
      "toolchain": ["/Library/MetalLabWorker/Toolchains/text-v1"],
      "steps": [
        ["/Library/MetalLabWorker/Toolchains/text-v1/build-engine", "{source}", "{scratch}"],
        ["/Library/MetalLabWorker/Toolchains/text-v1/smoke", "{scratch}", "{model}", "{inputs}/manifest.json"]
      ]
    }
  }
}
```

The controller accepts a patch digest and aliases. The broker resolves the registered argument arrays and substitutes only the four path placeholders above. Build tools must keep caches and target output inside `{scratch}`. MetalLab stages only the enrolled source roots. Dotfiles, recognized credentials, binary payloads and oversized files require a narrower contract. The enrolled data-only model is rehashed against the frozen baseline fingerprint. The controlled source and manifest directories are read-only. No dependency installation runs during a session.

## Verification and limits

After enrollment, run the packaged verifier from the controller's locked environment.

```sh
uv run --frozen python -c 'from metallab.science import verify_worker; print(verify_worker())'
```

The controller creates a disposable file canary and opens a loopback network witness. The broker establishes access to both from outside confinement, then runs a child process under an inherited deny-by-default macOS profile. Verification requires denied canary reads and writes, an independently observed marker written to approved scratch, zero sandbox network connections at the witness, a completed Metal command buffer and removal of a detached disposable descendant. The controller also verifies account separation and the scratch filesystem's capacity. A missing sandbox service, unavailable Metal entitlement, denied toolchain or permission mismatch leaves execution disabled. [Metal command buffer completion](https://developer.apple.com/documentation/metal/mtlcommandbufferstatus/completed)

A registered contract receives immutable baseline and candidate blobs copied from the owned object store, without Git metadata. The controller checks the reviewed candidate's SHA-256 before staging. Both sides run with the same enrolled policy and a distinct scratch directory. The controller stores the worker policy digest, host, OS, base and candidate tree. The smoke record contains worker-declared output. A performance verdict still requires independent measurement provenance, exact quality evidence and sufficient paired trials.

A single broker lease is active per worker. Each step has a wall deadline, bounded output, a process limit, a per-file limit and a quota-bounded scratch filesystem. The supervisor verifies the exclusive UID is idle before dispatch and reaps descendants, including those that create a new session. A controller cancellation touches a protected per-job marker and waits for cleanup. If the supervisor itself is forcibly killed, inspect processes under the dedicated UID and its owned staging records before explicitly resuming. Never signal processes belonging to the controller or to other accounts. Keep native acceptance runs restricted to reviewed code on the provisioned machine.
