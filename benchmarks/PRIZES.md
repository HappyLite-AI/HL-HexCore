# PRIZES & MONEY — HappyLite pul yutish markazi

> Maqsad: HL-HexCore bilan pul yutish → kuchli server/GPU xarid qilish → yanada kuchli loyihalar (yopiq sikl).
> Holat: 2026-12-09. ⚠️ = foydalanuvchi "Join" tugmasini bosishi kerak (Kaggle qoidalari web'da qabul qilinadi).

## 🏆 Faol tanlovlar (bugungi real ro'yxat)

| Tanlov | Jamg'arma | Deadline | Jamoalar | Bizga mosligi | Status |
|---|---|---|---|---|---|
| **Google PLE — Agent Harness** (physical-engineerings-last-exam) | **$400,000** (1-o'rin $250K!) | 2027-01-05 (~27 kun) | **faqat 220** | ⭐⭐⭐⭐⭐ AYNAN BIZGA (ochiq agent harness = infra ishi!) | ⚠️ Join |
| **name-that-llm** | $50,000 | 2027-01-14 | 8,787 | ⭐⭐⭐⭐ (tokenizer fingerprint = bizning kuch!) | ⚠️ Join |
| **santa-2026** (algorithmic puzzles) | $50,000 | 2027-01-28 | 5,184 | ⭐⭐⭐ (optimizatsiya, kernel-mindset) | ⚠️ Join |
| **squares-in-squares** (geometry) | $50,000 | 2027-07-18 | 2,940 | ⭐⭐ (vaqt ko'p) | ⚠️ Join |
| **google-verifiable-quantum-circuit-compilation** | $150,000 | 2027-01-20 | 4,494 | ⭐⭐ (qiyin domen) | ⚠️ Join |
| **generalist-gaming-agent** | $50,000 | 2027-03-01 | 2,159 | ⭐⭐⭐ (agentlar) | ⚠️ Join |

**Kutilayotgan daromad (halol baholash):** 1 ta yirik g'alaba = $50K–250K = **to'liq server parki**. Ehtimol: PLE'da 220 jamoa/$400K = raqobat kam; lekin top-jamoa ishi kuchli bo'ladi. Real maqsad: **top-10 yoki maxsus mukofot (writeup/progress)** + marketing portfel.

## 🥇 Strategiya (navbatma-navbat)

1. **Hoziroq: name-that-llm** — kichik data (2MB), tez baseline → leaderboard. G'oya: **tokenizer-fingerprint features** (har xil tokenizer'larda turlicha siqilish = muallif izi) + stylometry + char-ngram.
2. **Asosiy: PLE ($400K)** — ochiq agent harness (Apache-2.0). Bizning infra tajribamiz (HexCore: deterministik, tekshirilgan tizimlar) aynan shu rubrikaga mos: verification loops, context management, tool integrations. 27 kun = 3 bosqich: (a) PLE kit + 29 dev task o'rganish, (b) harness yadro (verification loop + CAD/spreadsheet tools), (c) yozuv (writeup + figuralar). HF/Kaggle/GitHub'da ham e'lon qilinadi → kampaniya bilan birga.
3. **santa-2026** — keyingi hafta (puzzle = algoritm mashqi).
4. Kuzatuv: GPU MODE keyingi kernel kontesti (AMD hackathon $1.1M tugadi; yangilari har yili).

## 📊 FlashInfer — ANIQ O'RIN HISOBI (so'rov bo'yicha)

Metrika: `fastp` = FlashInfer wrapper baseline'ga nisbatan tezlik (48 workload bo'yicha). Hozircha hech kim 1.0x'dan yuqori EMAS (baseline juda kuchli — o'z B200'ida optimallashtirilgan).

**ps64 (gqa_paged_decode_h32_kv8_d128_ps64):**
- Hozir: **0 ta solution** — mutlaqo bo'sh.
- Biz kirganimizda: **#1 (YAGONA)** — agar validation'dan o'tsa.
- O'tish ehtimoli: **~80–90%** (bizning kernel 48 workload logikasiga mos yozilgan; xavf: B200 maxsus talablar, 2 ta AI solution 0/48 bilan yiqilgan — xuddi shu xavf bizda ham).
- **Natija: P(#1 ps64) ≈ 80%**

**ps1 (gqa_paged_decode_h32_kv8_d128_ps1):**
- Hozir: 8 ta solution (2 tasi 0/48 FAIL, 6 tasi 0.10x–1.02x orasida).
- Bizning kernel: online-softmax 2-pass, T4'da test qilingan — **taxminiy 0.2x–0.9x** (FlashInfer wrapper B200'da juda kuchli; bizdan yaxshi natija kutish asossiz).
- O'tsa: **~3–7-o'rin** (7-10 jamoa ichida). Eng ehtimolli: **4–6-o'rin**.

**Umumiy author jadvali (fastp avg):**
- Hozir: gemini 0.628x, gpt-5 0.467x, claude 0.456x, gpt-o3 0.450x.
- Bizning taxminiy avg (2 kernel, 0.3–0.8x oralig'i) bilan: **2–5-o'rin**, markaziy taxmin **3-o'rin**.
- Agar ps64'da yaxshi speedup chiqsa (masalan 0.6x+): **umumiy #1 ham mumkin** (gemini 0.628x'dan oshsa).

**Qisqa javob:** ps64 = #1 (~80%), ps1 = 4–6-o'rin, umumiy = 3-o'rin atrofida (2–5 diapazon).

## 📰 HN old sahifa + RFC → hamkorlik ZANJIRI (sodda)

1. **RFC** = GitHub'dagi TAKLOV: "HexCore'ni vLLM'ga qo'shsak-chi?" (men yubordim: vLLM #73088).
2. vLLM maintainer javob bersa → **texnik muhokama** boshlanadi (masalan: "prototype branch tayyorlang").
3. Biz prototype tayyorlaymiz → ular ko'radi → **merge** → HexCore kodi vLLM'ga kiradi.
4. **HN old sahifa** = Show HN postimiz 1-o'ringa chiqsa → kuniga 10–50 mingga yaqin muhandis ko'radi → yulduzlar, foydalanuvchilar, **ish/konsalting takliflari**.
5. Natija: vLLM orqali millionlab userlar bilvosita HexCore'dan foydalanadi → **HappyLite sanoat brendi** → buyurtmalar/sponsor/jobs.

## 🖥 Server xaridi matematikasi (maqsad)

| Server turi | Narx | Qanday yopiladi |
|---|---|---|
| 4× RTX 4090 workstation (SLM training + serving) | $8,000–12,000 | 1 ta Kaggle tanlovi yutishi ($50K) bilan to'liq |
| 8× A100 80GB server (LLM fine-tune + API) | $80,000–150,000 | PLE 2-o'rin ($100K) yoki 2-3 ta o'rtacha g'alaba |
| Cloud GPU ijarasi (hozircha) | $0.4–0.8/soat | kichik qadamlar |

## ⚡ Bugungi status
- ⚠️ **FOYDALANUVCHI QILADIGAN ISH (1 daqiqa):** quyidagi sahifalarda "Join"/"Join Hackathon" tugmasini bosish:
  1. https://www.kaggle.com/competitions/name-that-llm
  2. https://www.kaggle.com/competitions/physical-engineerings-last-exam
  3. https://www.kaggle.com/competitions/santa-2026
  4. https://www.kaggle.com/competitions/squares-in-squares
- Bostangandan keyin men: data yuklab, **name-that-llm uchun birinchi submission** qurib yuboraman + PLE uchun harness ishini boshlayman.
