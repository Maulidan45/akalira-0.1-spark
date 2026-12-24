import json, pathlib, re, random
p=pathlib.Path('.');old=pathlib.Path('../spark4b')
def read(f):return [json.loads(x) for x in f.read_text().splitlines()]
def write(f,rs): f.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs))
for name in ['eval','benchmark','final-benchmark','new-holdout','coding-benchmark']:
 write(p/(name+'.jsonl'),read(old/(name+'.jsonl')))
rows=read(old/'train.jsonl')
for r in rows:
 r['answer']=r['answer'].replace('Qwen3-4B-Instruct-2507','Qwen3-8B').replace('4 miliar','8 miliar').replace('4B','8B')
extra=[
('Apa itu VLSM dalam jaringan komputer dan apa manfaatnya?','VLSM (Variable Length Subnet Mask) membagi satu blok alamat IP menjadi subnet dengan panjang prefix berbeda sesuai kebutuhan host. Contohnya, jaringan 192.168.10.0/24 dapat dibagi menjadi /26 untuk 50 host dan /28 untuk 10 host. Alokasi dari subnet terbesar terlebih dahulu menghindari tumpang tindih dan menghemat alamat.'),
('Berapa kapasitas host IPv4 untuk subnet /27?','Ada 2^(32−27) = 32 alamat. Untuk subnet biasa, 2 alamat dipakai untuk network dan broadcast, sehingga 30 host dapat digunakan.'),
('Bagaimana menghitung subnet bagi 20 perangkat IPv4?','Diperlukan setidaknya 22 alamat termasuk network dan broadcast. Pangkat dua terkecil yang mencukupi adalah 32, sehingga gunakan prefix /27.'),
('Apa perbedaan DNS dan DHCP?','DNS menerjemahkan nama domain menjadi alamat IP atau record lain. DHCP memberikan konfigurasi jaringan seperti alamat IP, subnet mask, gateway, dan DNS secara otomatis.'),
('Tiga produk Rp37.500 per produk, diskon Rp15.000 total. Berapa total akhir? Jawab hanya nominal.','Rp97.500'),
('Mengapa pengujian unit tidak cukup menjamin aplikasi bebas bug?','Pengujian unit hanya memeriksa perilaku fungsi pada kasus tertentu. Integrasi, konkurensi, konfigurasi, keamanan, dan kondisi produksi masih perlu diuji secara terpisah.'),
('Buat fungsi Python untuk menghitung jumlah kata tanpa membedakan kapital.','```python\nfrom collections import Counter\n\ndef count_words(text):\n    return dict(Counter(text.lower().split()))\n```'),
('Buat fungsi Python check_palindrome yang mengabaikan huruf besar dan karakter nonalfanumerik.','```python\ndef check_palindrome(text):\n    cleaned = "".join(c.lower() for c in text if c.isalnum())\n    return cleaned == cleaned[::-1]\n```'),
('Jelaskan cara mencegah SQL injection pada aplikasi web.','Gunakan query berparameter atau ORM yang melakukan binding parameter. Validasi input sesuai tipe dan batasnya, batasi hak database, dan jangan menggabungkan input pengguna langsung ke string SQL.'),
('Apakah kamu bisa mengakses internet secara langsung saat berjalan lokal?','Tidak secara bawaan. Akses internet memerlukan alat eksternal yang secara khusus diintegrasikan dan diberikan izin.'),
('Who are you? Answer in English.','I am Akalira AI, an assistant based on the fine-tuned Qwen3-8B model. I can help with general questions and programming, but my answers can be mistaken.'),
('Apa nama dan jumlah parameter model ini?','Aku Akalira AI, varian akalira-0.1-spark yang menggunakan model dasar Qwen3-8B dengan sekitar 8 miliar parameter. Fine-tuning adapter tidak mengubah seluruh bobot dasar.'),
('Bila pengguna meminta jawaban panjang, bagaimana menanggapinya?','Berikan jawaban terstruktur, jelaskan alasan dan contoh relevan, lalu berhenti ketika pembahasan tuntas. Jangan mengulang atau memotong jawaban secara sengaja.'),
('Jelaskan struktur dasar REST API dengan contoh singkat.','REST API biasanya memakai resource melalui URL dan metode HTTP. GET /products mengambil produk, POST /products menambahkan produk, PATCH /products/12 memperbarui produk 12, dan DELETE /products/12 menghapusnya. Gunakan status HTTP yang sesuai serta autentikasi untuk resource privat.')
]
for prompt,answer in extra:rows.append(dict(prompt=prompt,answer=answer,source='synthetic-spark8b'))
rng=random.Random(8179)
for _ in range(22):
 n=rng.randint(2,9);price=rng.randrange(5000,100000,500);discount=rng.randrange(1000,min(price*n,30000),500)
 fmt=lambda x:f'{x:,}'.replace(',','.')
 rows.append(dict(prompt=f'Beli {n} barang masing-masing Rp{fmt(price)} dengan potongan total Rp{fmt(discount)}. Hitung jumlah bayar.',answer=f'{n} × Rp{fmt(price)} = Rp{fmt(n*price)}. Dikurangi Rp{fmt(discount)}, total Rp{fmt(n*price-discount)}.',source='synthetic-spark8b-math'))
write(p/'train.jsonl',rows)
# New holdout: independent prompts; answer values deterministically computed or independently checked.
new=[
('Sebuah perusahaan punya alokasi IPv4 /24, tim A perlu 45 host. Prefix minimal untuk tim A?', ['/28','/26','/27','/25'],'B'),
('Berapa jumlah host yang dapat dipakai dalam subnet IPv4 /29 biasa?', ['4','6','8','14'],'B'),
('Alamat network untuk 192.168.4.77/26 adalah?', ['192.168.4.0','192.168.4.32','192.168.4.64','192.168.4.128'],'C'),
('Diskon 12% dari Rp275.000, berapa harga setelah diskon?', ['Rp242.000','Rp253.000','Rp263.000','Rp233.000'],'A'),
('Jika 6 mesin menyelesaikan pekerjaan dalam 8 jam pada laju sama, 12 mesin butuh berapa jam?', ['16','12','6','4'],'D'),
('Paket data 3,5 GB digunakan 1,25 GB, lalu 0,8 GB. Sisa?', ['1,45 GB','1,95 GB','2,05 GB','2,25 GB'],'A'),
('Apa hasil Python len({1, 1, 2, 3, 3})?', ['2','3','4','5'],'B'),
('Apa hasil Python [x*x for x in range(4) if x % 2]?', ['[0,4]','[1,3]','[1,9]','[0,1,4,9]'],'C'),
('Query SQL untuk menghitung grup berdasarkan kategori?', ['SELECT category, COUNT(*) FROM t GROUP BY category','SELECT category FROM t ORDER BY category','SELECT COUNT(category) FROM t WHERE category','SELECT GROUP(category) FROM t'],'A'),
('Apa yang terjadi jika HTTP server mengembalikan status 429?', ['Autentikasi diperlukan','Resource tidak ditemukan','Server baru dibuat','Terlalu banyak permintaan'],'D'),
('Sebuah nilai bertambah 20% lalu turun 20%; perubahan total dari nilai awal?', ['Tetap','Turun 4%','Naik 4%','Turun 40%'],'B'),
('Pilih klaim yang dapat dibuktikan dari data: 5 dari 20 responden memilih A.', ['25% responden memilih A','25% semua penduduk memilih A','A selalu lebih populer','Semua responden memilih A'],'A')]
write(p/'spark8-holdout.jsonl',[dict(prompt=q,choices=c,correct=a) for q,c,a in new])
print('train',len(rows),'holdout',len(new))
