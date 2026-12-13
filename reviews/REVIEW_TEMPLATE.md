# Independent phase review report

Copy this template to `reviews/IPR-0N.md` only when an external review is actually conducted. Do not pre-fill findings.

Keep **Section A (external reviewer)** unchanged after filing. Research-team and research-lead text belongs only in **Section B**.

---

## Section A — External reviewer (original report)

### A.1 Review metadata

| Field | Value |
| --- | --- |
| Review ID | IPR-0N |
| Phase | |
| Reviewer identity or model identifier | |
| Review date | |
| Exact reviewed commit SHA | |

### A.2 Evidence inspected

List repository paths, configurations, tests, logs, artifacts, and primary literature actually inspected. Mark each item as **verified** (directly inspected) or **reported/inaccessible**.

| Item | Location / citation | Status |
| --- | --- | --- |
| | | verified / reported / inaccessible |

### A.3 Executive assessment

### A.4 Findings

For each finding:

- **ID:** (e.g. IPR-0N-F1)
- **Severity:** Critical / Major / Minor / Advisory
- **Statement:**
- **Evidence:**
- **Scientific consequences:**
- **Remediation:**
- **Measurable acceptance criteria:**

### A.5 Alternative explanations

Identify the strongest competing explanation for the claimed or planned effects, given only the work in scope for this phase.

### A.6 Unverified or inaccessible evidence

### A.7 Final verdict

One of:

- PASS
- PASS WITH NON-BLOCKING RECOMMENDATIONS
- FAIL — REMEDIATION REQUIRED
- INSUFFICIENT EVIDENCE

---

## Section B — Research team (do not edit Section A)

### B.1 Research-lead response

The research lead evaluates the external findings here. Map each finding to accept, reject (with reason), or defer. Do not rewrite Section A.

### B.2 Remediation evidence and verification status

| Finding ID | Remediation commit / evidence | Independently verified? | Status |
| --- | --- | --- | --- |
| | | yes / no / not required | open / resolved |

Critical and Major findings must be resolved and independently verified before progression. Missing essential evidence blocks progression.

### B.3 Final gate decision

| Field | Value |
| --- | --- |
| Decision | CLEARED / NOT CLEARED |
| Decision date | |
| Decided by | Research lead recommendation; user retains final authority |
| Next authorized work | |
