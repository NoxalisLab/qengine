# Security

Please report vulnerabilities privately through GitHub's "Report a vulnerability" (Security tab of
the repository), not in a public issue. You will get an answer within a week.

Deployment notes:

- The HTTP front listens on `127.0.0.1` by default. Expose it only behind a reverse proxy with TLS, or
  set `API_KEY_FILE` (one bearer key per file, `chmod 600`); the key is passed to the container by
  name and never written by the package.
- The control port between the ranks (`CTRL_PORT`, TCP) and the RDMA exchange are unauthenticated: keep
  them on the direct link between the two machines, never on a shared network.
- The head container runs with `--network host`, `--ipc host`, `/dev/infiniband` and `IPC_LOCK`; the
  worker rank runs as the SSH user. Use a dedicated account.
- `fetch.sh` verifies every downloaded file against the sha256 published by Hugging Face and the draft
  head against `DRAFT_SHA256`.
