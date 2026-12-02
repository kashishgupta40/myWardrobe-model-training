# Security & Data Safety Policy

This repository adheres to strict security, data safety, and resource isolation standards.

---

## 🔐 Key Security Principles

1. **Zero Production Access**: This training repository contains NO credentials, API keys, database connection strings, or access tokens for Neon PostgreSQL, Google Cloud, Firebase, or production servers.
2. **Zero Code Injection**: Training scripts are strictly audited to prevent arbitrary code execution during checkpoint loading. All checkpoints MUST be loaded using standard PyTorch weights loading utilities.
3. **Least-Privilege External Access**: External contributors receive `Write` permission ONLY to this training repository. They NEVER receive `Admin` permissions or access to the main application repository (`kashishgupta40/myWardrobe`).
4. **Data Isolation**: Raw private user photos are strictly excluded from this repository. All datasets used for training are anonymized, open-source, or synthesized under consent.

---

## 🚩 Reporting Security Issues

If you discover a security vulnerability or accidental credential exposure in this repository, please report it immediately to the repository owner.
