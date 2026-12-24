# Menjalankan Spark 8B untuk akalira.com

Paket ini memuat adapter hasil fine-tuning, bukan seluruh bobot dasar. Download bobot GGUF yang dipin menggunakan `python fetch_weights.py` setelah `pip install requests`. Untuk reproduksibilitas, checksum dan URL setiap bobot ada di model-info.json. Pakai llama.cpp b13683 sesuai sistem operasi/hardware, dari https://github.com/ggml-org/llama.cpp/releases/tag/b13683; gunakan file binary yang mendukung GPU jika ingin GPU offload. Jangan menjalankan versi tanpa adapter dan menyebutnya Spark.

## CPU / Windows
Jalankan dari folder hasil ekstraksi. Ganti path server dengan binary yang benar.

```powershell
python -m pip install requests
python fetch_weights.py
python spark_chat.py --server "C:\llama\llama-server.exe"
```

Untuk prompt tunggal, gunakan `--prompt "Apa itu VLSM?"`. Mode default tidak membatasi jumlah token keluaran secara arbitrer, tetapi jawaban harus berhenti saat EOS atau kapasitas konteks. Opsi `--max-tokens` tersedia bila pengguna ingin batas eksplisit. `--think` mengaktifkan mode reasoning yang lebih lambat. 

## API
Buat API key acak kuat secara lokal, simpan sebagai environment variable AKALIRA_API_KEY, jangan tempelkan token di repo atau di client browser. Misal PowerShell:
```powershell
$env:AKALIRA_API_KEY = python -c "import secrets; print(secrets.token_urlsafe(32))"
python serve_spark.py --server "C:\llama\llama-server.exe" --base "optimized\Qwen3-8B-Q4_K_M.gguf" --profile cpu-compact
```
Linux:
```bash
export AKALIRA_API_KEY="$(python -c 'import secrets;print(secrets.token_urlsafe(32))')"
python serve_spark.py --server /path/to/llama-server --base optimized/Qwen3-8B-Q4_K_M.gguf --profile cpu-compact
```

API kompatibel dengan OpenAI Chat Completions pada loopback `http://127.0.0.1:8083/v1/chat/completions`. Model alias `akalira-0.1-spark`. Gunakan Bearer key. Untuk streaming kirim `"stream": true`; hapus `max_tokens` jika tidak memerlukan batas eksplisit. Jika memilih Q3_K_M, gunakan file Q3 pada argumen base.

## Hosting
- Vercel: tempatkan frontend/Next.js dan backend proxy, bukan model berat. Server model terpisah (VPS/GPU) menjalankan llama-server.
- HTTPS reverse proxy ke endpoint loopback, firewall, autentikasi, rate limit, antrean satu slot, observasi RAM dan batas concurrency. Jangan membuka port llama-server langsung ke internet.
- Simpan URL dan API key pada environment backend Vercel/Railway, tidak pada variabel NEXT_PUBLIC_ atau source frontend. Client meminta backend website, backend meneruskan ke model melalui TLS. Gunakan SSE untuk streaming dan konfigurasi timeout sesuai platform.
- Profil GPU standard 32.768 konteks native; profil GPU long 131.072 memakai YaRN. Dukungan 131K upstream terdokumentasi, **belum** teruji di GPU untuk Spark. Penggunaan VRAM bergantung quantization, KV cache, buffer, dan concurrency; 256K belum divalidasi.
- Server cloud ini hanya untuk pengujian privat, bukan hosting publik 24/7. Jangan menganggap hosting API gratis hanya karena repositori model gratis.

## Publikasi
Hugging Face: unggah file adapter_model.safetensors, adapter_config.json, model card README.md, tokenizer terkait, LICENSE, NOTICE, model-info.json, dan GGUF adapter serta petunjuk. Jangan upload bobot dasar berukuran GB yang tidak diubah jika pengguna hanya memerlukan adapter. GitHub: source, dokumentasi, dataset sintetis, benchmark, dan jika diinginkan adapter kecil (Git LFS/Xet sesuai platform). Verifikasi pemilik dan visibility sebelum publikasi.
