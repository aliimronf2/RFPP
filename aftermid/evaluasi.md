## Akar Masalah yang Teridentifikasi

1. BoW tidak di-reduce dimensi yang setara dengan TF-IDF. BoW pakai `CountVectorizer(max_features=5000)` lalu diseleksi ke 3000 fitur via chi-square — sama persis dengan TF-IDF. Perbedaannya: BoW menyimpan frekuensi mentah (raw count), TF-IDF menyimpan bobot log-normalized. Pada dataset SpamAssassin yang teksnya cukup panjang dan kosakata konsisten, SVM + raw count ternyata sudah cukup diskriminatif — IDF tidak menambah banyak. Ini bukan kesalahan desain, tapi kesimpulan "TF-IDF lebih baik" tidak terdukung data.

2. TF-IDF+Bigram dibangun dari BoW + Bigram yang sudah diseleksi chi-square secara terpisah. Proses fusi: TF-IDF (3000 fitur) + Bigram (3000 fitur) → 6000 fitur. Namun masing-masing sudah melalui seleksi chi-square yang independen sebelum digabung. Artinya seleksi chi-square tidak melihat gabungan fitur, sehingga ada fitur redundan yang lolos. Ini secara tidak sengaja "menguntungkan" fusi karena SVM dengan 6000 fitur tetap konvergen dengan RBF kernel — tapi representasi ini belum optimal dan tidak fair dibanding 3000 fitur tunggal.

3. Tidak ada feature scaling sebelum SVM (sparse features). BoW menghasilkan nilai integer (raw count 0–100+), sedangkan TF-IDF sudah di-normalize ke ~0–1 secara implisit oleh sublinear_tf. SVM dengan kernel RBF sensitif terhadap skala fitur. Tanpa StandardScaler atau MaxAbsScaler, BoW masuk ke SVM dengan nilai yang jauh lebih besar daripada TF-IDF. Secara teori ini seharusnya merugikan BoW — tapi pada praktiknya SVM menemukan hyperplane yang okay karena chi-square sudah menyaring fitur yang paling kontrastif.

4. Data leakage kecil: preprocessing full_text dilakukan sebelum split. Kolom `full_text` dibuat dari seluruh dataset (subject + body), lalu baru di-split. Vectorizer di-fit hanya pada X_train — ini sudah benar. Tapi jika ada normalisasi global atau cleaning yang bergantung pada statistik corpus (misal: hapus kata yang muncul < N kali di seluruh data), itu bisa bocor ke test set. Dari kode yang ada, risikonya kecil tapi perlu dicatat.

5. Gap antar metode sangat kecil - bisa jadi noise statistik. Semua top-5 model berada dalam rentang 0.7% F1. Dengan test set 1211 sampel (~380 spam), selisih 0.0038 F1 hanya berarti beberapa sampel berbeda. Tanpa uji signifikansi statistik (McNemar test atau bootstrap CI), perbandingan peringkat tidak bisa diklaim bermakna secara ilmiah.

## Rekomendasi untuk Presentasi
1. Lakukan McNemar test antara BoW+SVM vs TF-IDF+SVM. Ini akan membuktikan apakah selisih F1 0.006 itu signifikan atau tidak. Jika p > 0.05, berarti kedua model statistically equivalent — bukan anomali, tapi karakteristik dataset.

2. Tambahkan analisis confusion matrix per metode. BoW+SVM punya recall lebih tinggi (0.9737 vs 0.9664 TF-IDF+SVM) tapi precision lebih rendah. Ini menunjukkan trade-off berbeda, bukan satu metode lebih baik secara universal.

3. Ubah narasi kesimpulan: dari "BoW lebih buruk dari TF-IDF" ke "BoW kompetitif pada dataset ini". Jelaskan alasannya: SpamAssassin corpus punya distribusi kata yang sangat kontrastif antara spam dan ham, sehingga frekuensi mentah sudah diskriminatif. TF-IDF unggul lebih jelas pada corpus yang lebih heterogen.

4. Untuk fusi TF-IDF+Bigram, terapkan chi-square setelah fusi, bukan sebelum. Gunakan hstack([X_tfidf_raw, X_bigram_raw]) lalu satu kali SelectKBest(chi2, k=3000) pada gabungan. Ini akan lebih jujur dan kemungkinan meningkatkan performa.

Berikut analisis lengkapnya berdasarkan notebook kalian.

Masalah utama bukan di implementasi — tapi di interpretasi. BoW unggul atas TF-IDF bukan karena ada kesalahan teknis yang fatal, melainkan karena karakteristik SpamAssassin Corpus memang mendukung raw count.

Penjelasan intinya:

Dataset SpamAssassin punya kosakata yang sangat kontrastif — kata-kata spam ("free", "click", "offer", "buy") muncul sangat sering di email spam dan hampir tidak pernah di ham. Kondisi ini membuat raw frequency dari BoW sudah sangat diskriminatif. IDF seharusnya "menghukum" kata yang terlalu umum, tapi di dataset ini kata-kata yang umum di spam justru jarang di ham, jadi bobot IDF tidak banyak membantu — bahkan bisa sedikit mengurangi sinyal.

Ada satu bug teknis nyata yang perlu kalian perbaiki sebelum presentasi: feature selection chi-square untuk TF-IDF+Bigram dilakukan per komponen sebelum fusi, bukan pada gabungan fitur. Artinya 6000 fitur yang masuk ke SVM bisa mengandung redundansi yang tidak tersaring. Ini tidak "merusak" hasil, tapi metodologinya kurang ketat dan rentan dipertanyakan dosen.

Untuk presentasi 3 hari lagi, fokus pada tiga hal: jalankan McNemar test (bisa dengan 10 baris kode), ubah narasi kesimpulan, dan siapkan penjelasan tentang trade-off recall vs precision antara BoW dan TF-IDF — itu justru bisa jadi poin diskusi yang menarik di kelas.