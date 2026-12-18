# SANE / MultiZoo protocol boundary matrix

This is a source-review checklist, not a claim that every row has been traced in the published paper run.

| Item | Strict ORIGIN H1 | Public MultiZoo-SANE workflow evidence | Status |
|---|---|---|---|
| Heterogeneous checkpoint populations | Allowed in B | Explicit method contribution | Direct prior art |
| Target-family population exposure | Matched across A/B/C | Model-zoo training | Compare exact splits |
| Target-instance anchor checkpoint | Forbidden | Sampling config must be traced | Unresolved per paper run |
| Target images / probes | Forbidden | README documents anchor image dataset | Workflow dependency established |
| Target validation ranking | Forbidden | Exact execution path must be traced | Unresolved per paper run |
| BN recalibration | Forbidden | Sampling implementation must be traced | Unresolved per paper run |
| Gradient updates | Forbidden | Zero epochs does not rule out buffer changes or selection | Separate |
| Full executable target state | Required | Verify emitted tensors and buffers | Reproduction required |

## Claims discipline

Zero-shot in a paper title or abstract is not a complete information-flow specification. Record exact inputs and state mutations. Do not infer use of labels, test leakage, or BN recalibration from an anchor-dataset dependency alone.