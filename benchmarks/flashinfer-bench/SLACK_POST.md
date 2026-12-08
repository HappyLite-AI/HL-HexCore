# Slack post draft — `#flashinfer-bench` (FlashInfer workspace)

> Invite link if needed: https://join.slack.com/t/flashinfer/shared_invite/zt-379wct3hc-D5jR~1ZKQcU00WHsXhgvtA
> Fill in the two `<...>` placeholders after the PR is open and the validation
> kernel has finished, then paste. Keep the honest-notes paragraph — the
> benchmark README asks for truthful expectations.

---

Hi `#flashinfer-bench` 👋 — we'd like to enter **HL-HexCore** in the FlashInfer-Bench leaderboard.

**Solutions** (GQA paged decode, Llama-3-8B class: 32 q-heads / 8 kv-heads / head_dim 128):

| Definition | Page size | Solution |
|---|---|---|
| `gqa_paged_decode_h32_kv8_d128_ps64` | 64 | `hexcore_paged_decode` |
| `gqa_paged_decode_h32_kv8_d128_ps1` | 1 | `hexcore_paged_decode_ps1` |

- **PR:** `<link to PR on flashinfer-ai/flashinfer-trace>`
- **Validation log (public Kaggle kernel, Tesla T4):** https://www.kaggle.com/code/happylite/hl-hexcore-flashinfer-bench-validation
- **Engine / repo:** https://github.com/HappyLite-AI/HL-HexCore (Apache-2.0)

Honest expectations for a first submission: the attention output comes from
HexCore's CUDA paged-decode kernel, but `lse` is still computed outside the
kernel (in-kernel `lse` is on our roadmap), and our DRAM-bandwidth utilization
is currently 8–17 % vs 70 %+ for tuned kernels — so we expect ranks **below**
the FlashInfer baseline until the optimization roadmap lands. The point of
entering now is to prove the mechanism end-to-end and let every future
optimization show up as a rank delta on the public board. Happy to iterate on
any numerical-tolerance issues you see.

Thanks! — Happy Lite
