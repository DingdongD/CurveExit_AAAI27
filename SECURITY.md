# Security and Privacy

Do not commit credentials, private paths, environment dumps, dataset files,
weights, proprietary scenes, or personally identifying logs. Keep secrets
in your own environment and report a leaked credential through GitHub's
private vulnerability reporting when available. Do not post live secrets
in an issue. Rotate compromised credentials rather than only deleting a file.

The static demo sends no point clouds or user state to a server and has no
analytics, accounts, or runtime external scripts. Links to GitHub are
explicit navigation only. Data export is a local browser download.

Before publishing changes:

```bash
python scripts/check_release.py
python scripts/release_manifest.py --write
git diff --cached --stat
```

The scanner is defense in depth, not a proof of anonymity or a replacement
for manual review. It checks candidate tracked/nonignored files, common
credential/private-path markers, PDF metadata, embedded PDF files, and
forbidden binaries/data artifacts. Public scientific citations, required
upstream copyright notices and the requested repository URL are preserved.

This public repository's account identity, activity, and Git metadata remain
visible. Content sanitization cannot make a personal GitHub account anonymous.
