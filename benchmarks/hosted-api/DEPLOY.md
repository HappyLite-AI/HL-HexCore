# Hosted API — how to get one (for Artificial Analysis & friends)

Goal: a **public, persistent, OpenAI-compatible endpoint** serving a model we control.
Artificial Analysis (AA) will call `POST /v1/chat/completions` repeatedly to measure
tokens/sec, TTFT, and quality — then list us with a price. They need: endpoint URL,
model name, pricing, contact. (No self-serve submit button: it's via their evaluation/contact form.)

## Option A — GPU pod rental (recommended, fastest: ~1–2 hours)

**Providers:** RunPod, Vast.ai, Hyperbolic, Lambda — any RTX 4090/A10/L4 ($0.3–0.8/h).

1. Rent a pod (pick an image with CUDA 12.x + Docker, **expose TCP port 8000**).
2. SSH in (or paste in the pod terminal) and run `deploy_vllm.sh` (below).
3. You get: `https://<pod-host>:8000/v1` + an API key → give both to AA.

I can do steps 2–3 for you — just paste me the pod SSH command / terminal access.

## Option B — HF Inference Endpoints (managed, ~$0.5+/h)

huggingface.co → Inference → Endpoints → deploy `Qwen/Qwen2.5-3B-Instruct` (or our fine-tune later)
→ get the endpoint URL + HF token as the key. Least ops work, slightly pricier.

## Option C — your own GPU machine

Any Linux box with an NVIDIA GPU (≥8 GB for Qwen2.5-3B fp16). Run `deploy_vllm.sh`,
port-forward with a tunnel (Cloudflare Tunnel free, or a VPS reverse proxy + TLS).
Must be reachable from the internet (AA probes from outside).

## Option D — free demo only (NOT for AA)

Colab + `cloudflared` tunnel gives a public URL in 5 minutes — fine for a live demo,
not for AA (needs days of stable uptime). Use only as a preview.

---

## deploy_vllm.sh (ready to run on any CUDA ≥12 box)

```bash
#!/usr/bin/env bash
set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen2.5-3B-Instruct}
PORT=${PORT:-8000}
API_KEY=${API_KEY:-$(openssl rand -hex 24)}
Served_NAME=${SERVED_NAME:-hl-hexcore-3b}

pip install -q "vllm>=0.35"

# OpenAI-compatible server; AA will call /v1/chat/completions
nohup python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name "$Served_NAME" \
  --host 0.0.0.0 --port "$PORT" \
  --api-key "$API_KEY" \
  --max-model-len 32768 \
  > /tmp/vllm-server.log 2>&1 &

echo "Waiting for server..."
for i in $(seq 1 60); do
  curl -sf "http://localhost:$PORT/health" >/dev/null 2>&1 && break
  sleep 2
done

echo "=============================================="
echo " Endpoint : http://<THIS-HOST>:$PORT/v1"
echo " Model    : $Served_NAME"
echo " API key  : $API_KEY"
echo " Test     : curl http://localhost:$PORT/v1/chat/completions \\"
echo "   -H \"Authorization: Bearer $API_KEY\" -H 'Content-Type: application/json' \\"
echo "   -d '{\"model\":\"$Served_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}'"
echo "=============================================="
```

Notes:
- Put the API key in a header: `Authorization: Bearer <key>`.
- For a real deployment add TLS (Caddy/Traefik or provider's HTTPS URL).
- AA traffic is modest (a few hundred requests/day) — one small GPU is enough.

## What to send Artificial Analysis

Contact: https://artificialanalysis.ai/ (evaluations / "list your model" contact form)

Template:

> Subject: Model listing — hl-hexcore-3b (OpenAI-compatible endpoint)
>
> We'd like to list our model on Artificial Analysis:
> - Provider name: HL-HexCore (or your brand)
> - Endpoint: https://<host>/v1 (OpenAI-compatible chat completions)
> - Model id: hl-hexcore-3b
> - Context length: 32,768
> - Pricing: $<X.XX> per 1M input tokens / $<Y.YY> per 1M output tokens
> - Notes: long-context KV engine (INT4/INT2 paged cache) — public benchmarks: <STATUS link>
> - Contact: <email>

After they probe it, a listing appears in their provider tables (speed/price/quality).

## Pricing suggestion (set your own!)

| Model | Input /1M | Output /1M | Rationale |
|---|---|---|---|
| hl-hexcore-3b | $0.03 | $0.06 | undercut small-model market; volume play |
| hl-hexcore-8b (later) | $0.10 | $0.20 | mid-market |

## Checklist

- [ ] Choose option A/B/C
- [ ] Launch server (`deploy_vllm.sh`)
- [ ] Verify /health + a real chat completion
- [ ] Keep it up ≥7 days (AA probing window)
- [ ] Submit to AA contact form (template above)
- [ ] Send me the endpoint URL + key — I'll update README/STATUS/marketing with the listing
