# renance-cerebras-worker

Paced section-by-section batch generator using Cerebras `qwen-3.8-27b` to generate Renance university course notes, MCQs, and theory questions straight to Cloudflare R2 and Supabase.

All credentials are stored strictly in GitHub Actions Secrets (`CEREBRAS_API_KEYS`, `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `SUPABASE_DATABASE_URL`).
