"""One-off helper that writes golden_set.jsonl. Edit the rows here, then rerun."""
import json

I, II = "BAB I", "BAB II"
S = {
 "A1": (I, "A. Registrasi Mahasiswa"), "B1": (I, "B. KARTU TANDA MAHASISWA"),
 "C1": (I, "C. Nomor Induk Mahasiswa (NIM)"), "D1": (I, "D. Beban dan Masa Studi"),
 "E1": (I, "E. Kalender Akademik"), "F1": (I, "F. Status Aktif"),
 "G1": (I, "G. Status Non-aktif (N)"), "H1": (I, "H. Status Cuti Akademik"),
 "I1": (I, "I. Status Undur Diri"), "J1": (I, "J. Mutasi"),
 "K1": (I, "K. Status Drop Out (DO) / Putus Studi"), "L1": (I, "L. Defer / Tunda kuliah"),
 "A2": (II, "A. Penetapan Kelulusan"), "B2": (II, "B. Yudisium"), "C2": (II, "C. Wisuda"),
 "D2": (II, "D. Ijazah, Transkrip Akademik, dan Surat Keterangan Pendamping Ijazah"),
 "E2": (II, "E. Pelaporan Status Kelulusan"), "F2": (II, "F. Gelar"),
 "G2": (II, "G. Penghargaan"), "H2": (II, "H. Etika Akademik"),
}

# (sections, style, question, reference answer)
A = [
 (["A1"], "formal", "Apa saja tujuan registrasi mahasiswa?", "Menertibkan kegiatan akademik tiap semester, mengetahui jumlah mahasiswa aktif (student body), mendapatkan data aktivitas akademik, dan menyusun data pelaporan ke PDDikti."),
 (["A1"], "formal", "Surat keterangan bebas narkoba untuk mahasiswa baru harus menguji minimal berapa parameter zat?", "Minimal tiga parameter zat, diterbitkan lembaga medis atau BNN."),
 (["A1"], "formal", "Kapan mahasiswa baru mendapatkan NIM?", "Setelah data dinyatakan valid oleh tim registrasi dan mahasiswa membayar UKT dan IPI."),
 (["A1", "F1"], "casual", "gimana caranya biar status gw aktif tiap semester?", "Lakukan registrasi administrasi (bayar UKT sesuai jadwal) dan registrasi akademik (perbarui data, registrasi kepenasihatan, isi KRS online yang disetujui DPA)."),
 (["B1"], "formal", "Jika KTM cetak hilang atau rusak, mahasiswa harus ke mana?", "Mendatangi pihak bank yang ditunjuk Unesa."),
 (["B1"], "formal", "Di aplikasi apa KTM bisa diakses secara online?", "SIDIA."),
 (["C1"], "formal", "NIM Unesa terdiri dari berapa digit dan apa arti digit 5 sampai 8?", "11 digit; digit 5-8 adalah kode program studi."),
 (["D1"], "formal", "Berapa masa studi maksimal untuk mahasiswa S-1 di Unesa?", "Maksimal 14 semester."),
 (["D1"], "formal", "Berapa beban belajar minimal jenjang sarjana?", "Minimal 144 sks dengan masa tempuh kurikulum 8 semester."),
 (["D1"], "casual", "kalau IPK tinggi bisa ambil sks lebih banyak ga? maksimal berapa?", "Bisa, mahasiswa sarjana berprestasi tinggi setelah dua semester pertama dapat mengambil maksimum 24 sks."),
 (["D1"], "formal", "Berapa masa studi maksimal program doktor?", "Maksimal 12 semester."),
 (["E1"], "formal", "Kapan semester genap dimulai dan berakhir?", "Dimulai 1 Februari dan berakhir 31 Juli."),
 (["F1"], "formal", "Apa yang dimaksud dengan status aktif?", "Mahasiswa yang telah melakukan registrasi administrasi dan registrasi akademik, sehingga berhak atas layanan dan kegiatan akademik."),
 (["G1"], "formal", "Apa akibat jika mahasiswa berstatus non-aktif?", "Tidak dapat mengikuti kegiatan akademik pada semester berjalan dan semester itu tetap dihitung sebagai masa studi."),
 (["G1"], "formal", "Kapan surat keputusan status non-aktif diterbitkan?", "Pada akhir semester."),
 (["H1"], "formal", "Berapa lama maksimal cuti akademik?", "Sebanyak-banyaknya 2 semester selama masa studi."),
 (["H1"], "formal", "Apakah mahasiswa penerima beasiswa boleh mengajukan cuti akademik?", "Tidak diperkenankan."),
 (["H1"], "formal", "Kapan batas waktu pengajuan cuti kuliah?", "Paling lambat perkuliahan minggu ke-4."),
 (["H1"], "casual", "bisa ga cuti pas semester 1?", "Tidak bisa, kecuali karena keadaan yang dibenarkan pimpinan Universitas."),
 (["H1"], "formal", "Melalui aplikasi apa pengajuan cuti dilakukan?", "Mahasiswa mengajukan dan mengunggah dokumen di SIDIA; DPA, koorprodi, dan tim registrasi memproses di SIAKADU."),
 (["I1"], "formal", "Jelaskan mekanisme undur diri di UNESA secara lengkap.", "Ajukan online via SIAKADU, surat diketahui dan ditandatangani orang tua/wali dengan alasan jelas, disetujui DPA, divalidasi koorprodi, dicek tim registrasi (mata kuliah yang diprogram dihapus), surat balasan via SIAKADU, ditetapkan Keputusan Rektor."),
 (["I1"], "formal", "Surat pengajuan undur diri wajib ditandatangani oleh siapa?", "Orang tua/wali."),
 (["I1"], "casual", "kalau gw undur diri, dapet dokumen apa?", "Surat keterangan pernah berkuliah dan transkrip akademik."),
 (["J1"], "formal", "Apa syarat sks dan IPK untuk mutasi program sarjana?", "Sudah menempuh minimal 2 semester, menyelesaikan minimal 40 sks dengan IPK >= 3,00."),
 (["J1"], "formal", "Bolehkah mahasiswa program kependidikan mutasi ke program non-kependidikan?", "Tidak boleh, begitu juga sebaliknya."),
 (["J1"], "formal", "Apa syarat akreditasi perguruan tinggi asal untuk mutasi dari luar UNESA?", "Perguruan tinggi asal terakreditasi Unggul (A) dan akreditasi prodi asal minimal sama dengan prodi tujuan."),
 (["J1"], "formal", "Bagaimana prosedur mutasi ke luar UNESA?", "Selesaikan administrasi keuangan, ajukan permohonan tertulis menyebut universitas tujuan dengan tanda tangan DPA, koorprodi, dan Dekan; Dekan membuat surat pengantar ke WR I; diproses Direktorat Akademik dan tim registrasi; status dilaporkan ke PDDikti."),
 (["J1"], "formal", "Apa yang harus dilakukan mahasiswa setelah mutasi antar prodi diterima?", "Melakukan daftar ulang untuk mendapatkan NIM baru."),
 (["J1"], "formal", "Pada mutasi dari luar UNESA, konversi mata kuliah dilakukan di sistem apa?", "SIMREG, oleh koordinator prodi."),
 (["K1"], "formal", "Dalam kondisi apa mahasiswa dikenai drop out?", "Semester 2 IPK < 1,00; semester 4 IPK < 2,00 dengan sks < 30; non-aktif 3 semester; menjalani pidana penjara; masa studi habis."),
 (["K1", "G1"], "casual", "kalau gw ga bayar UKT 3 semester bakal di DO ga?", "Ya. Tidak registrasi membuat status non-aktif, dan non-aktif 3 semester (tidak harus berurutan) termasuk syarat DO."),
 (["K1"], "formal", "Siapa yang menetapkan status drop out?", "Rektor, berdasarkan usulan fakultas (koorprodi melalui Dekan)."),
 (["K1"], "formal", "Siapa yang membuat peringatan tertulis I untuk mahasiswa?", "Koordinator program studi dengan diketahui Dekan, dikirim ke orang tua dengan tembusan BK Fakultas/Jurusan."),
 (["L1"], "formal", "Siapa yang boleh mengajukan defer atau tunda kuliah?", "Calon mahasiswa baru magister atau doktor jalur beasiswa yang lolos seleksi, hanya untuk semester pertama."),
 (["L1"], "formal", "Apa yang terjadi jika setelah defer camaba tidak aktif di semester pertama dan kedua?", "Pada semester ketiga camaba harus melakukan pendaftaran kembali."),
 (["A2"], "formal", "Berapa IPK minimal untuk dinyatakan lulus?", "IPK minimal 2,50, nilai MKWU minimal C, dan tidak ada nilai E."),
 (["A2"], "formal", "Berapa batas maksimal nilai D untuk kelulusan?", "Maksimal 5% dari seluruh sks yang dicapai."),
 (["A2", "D2"], "casual", "tanggal lulus gw itu dihitung dari tanggal apa?", "Tanggal penerbitan SPK; tanggal ijazah berbeda dengan tanggal SPK."),
 (["A2"], "formal", "Siapa yang menandatangani Surat Penetapan Kelulusan?", "Dekan, diterbitkan fakultas."),
 (["B2"], "formal", "Berapa skor TOEFL minimal untuk mendaftar yudisium?", "Minimal 425 (Jurusan Bahasa Inggris 525), divalidasi Pusat Bahasa Unesa."),
 (["B2"], "formal", "Apa ketentuan pas foto untuk yudisium?", "Ukuran 3x4 latar biru dan putih, jas almamater berlogo Unesa di kanan, kemeja putih, pria berdasi, tanpa kacamata, tidak memperlihatkan gigi."),
 (["B2"], "formal", "Apa yang dimaksud pemuncak yudisium?", "Mahasiswa dengan IPK tertinggi dan masa studi terpendek dalam satu periode yudisium, ditetapkan fakultas lewat SK."),
 (["B2"], "formal", "Berapa masa studi maksimal S-1 untuk mendapat predikat pujian?", "Maksimal 4 tahun; tidak berlaku untuk program alih jenjang."),
 (["B2"], "casual", "toefl gw belum lulus padahal udah semester 13, masih bisa yudisium ga?", "Bisa. Angkatan kritis (semester 13-14) dapat mengunggah Surat Pernyataan yang divalidasi petugas akademik fakultas."),
 (["C2"], "formal", "Berapa kali wisuda dilaksanakan dalam satu tahun akademik?", "Minimal tiga kali."),
 (["C2"], "formal", "Seperti apa bentuk samir untuk lulusan S-1?", "Tampak belakang berbentuk trapesium dengan garis pinggir warna fakultas."),
 (["C2"], "formal", "Apa warna kuncir (tassel) topi wisuda?", "Hitam; topi berbentuk segi lima dan berwarna hitam."),
 (["D2"], "formal", "Melalui aplikasi apa ijazah diambil?", "SIANI, setelah tidak mempunyai tanggungan."),
 (["D2"], "formal", "Siapa yang menandatangani ijazah Unesa?", "Dekan dan Rektor secara elektronik; ditulis dua bahasa dengan Nomor Ijazah Nasional."),
 (["D2"], "formal", "Apa saja isi Surat Keterangan Pendamping Ijazah (SKPI)?", "Data mahasiswa, capaian pembelajaran lulusan, level KKNI, persyaratan penerimaan, bahasa pengantar, sistem penilaian, dan lama studi."),
 (["E2"], "formal", "Data apa saja yang dilaporkan ke PDDikti saat pelaporan status kelulusan?", "IPK, tanggal lulus, nomor SK Yudisium, tanggal yudisium, nomor ijazah, dan periode kelulusan."),
 (["F2"], "formal", "Apa gelar lulusan S-1 Teknik Informatika?", "S.Kom. (Sarjana Komputer)."),
 (["F2"], "formal", "Apa gelar lulusan S-1 Gizi?", "S.Gz. (Sarjana Gizi)."),
 (["F2"], "formal", "Apa gelar lulusan D-IV Tata Boga?", "S.Tr.Par. (Sarjana Terapan Pariwisata)."),
 (["G2"], "formal", "Kapan mahasiswa berpeluang mendapatkan beasiswa?", "Setelah menempuh 2 semester dan memiliki prestasi akademik."),
 (["H2"], "formal", "Apa sanksi bagi mahasiswa yang menyontek atau melakukan plagiasi?", "Dinyatakan tidak lulus dan mendapat nilai E pada mata kuliah tersebut."),
 (["H2"], "casual", "kalau ketahuan malsuin tanda tangan dosen, sanksinya apa?", "Seluruh mata kuliah yang diprogram pada semester berjalan dinyatakan tidak lulus atau nilai E."),
 (["H2"], "formal", "Apa sanksi memalsukan surat persyaratan yudisium?", "Kelulusannya ditangguhkan pada semester berjalan."),
]

# (style, question, why it is not answerable from the document)
U = [
 ("formal", "Berapa nominal UKT untuk prodi Sains Data?", "Pedoman tidak memuat besaran UKT."),
 ("formal", "Apa gelar lulusan S-1 Sains Data?", "Prodi tercantum di tabel gelar tetapi kolom gelarnya kosong."),
 ("formal", "Bagaimana cara mendaftar beasiswa KIP Kuliah?", "Tidak dibahas."),
 ("formal", "Apa syarat mengikuti KKN?", "Tidak dibahas."),
 ("casual", "perpus pusat unesa buka jam berapa?", "Tidak dibahas."),
 ("formal", "Bagaimana prosedur pendaftaran sidang skripsi?", "Skripsi disebut sebagai syarat lulus, tetapi prosedur sidang tidak dibahas."),
 ("formal", "Berapa biaya wisuda di Unesa?", "Tidak dibahas."),
 ("casual", "kalau nilai gw salah input, gimana cara ngajuin perbaikan nilai?", "Tidak dibahas."),
 ("formal", "Apa syarat konversi sks program MBKM?", "Tidak dibahas."),
 ("formal", "Kapan tanggal wisuda periode berikutnya?", "Tanggal ditetapkan pimpinan, tidak tercantum."),
 ("formal", "Siapa rektor Unesa saat ini?", "Tidak dibahas."),
 ("formal", "Bagaimana cara mengajukan penurunan UKT?", "Tidak dibahas."),
 ("formal", "Apa syarat tinggal di asrama mahasiswa Unesa?", "Tidak dibahas."),
 ("formal", "Berapa rentang IPK untuk predikat cumlaude?", "Tabel predikat ada di PDF asli tetapi tidak terekstrak sebagai teks, jadi tidak ada di korpus."),
 ("casual", "bisa ga ganti dosen pembimbing skripsi? caranya gimana?", "Tidak dibahas."),
]

rows = []
for i, (secs, style, q, ref) in enumerate(A, 1):
    rows.append({"id": f"a{i:02d}", "question": q, "answerable": True, "style": style,
                 "gold_sections": [f"{S[s][0]} | {S[s][1]}" for s in secs], "reference_answer": ref})
for i, (style, q, why) in enumerate(U, 1):
    rows.append({"id": f"u{i:02d}", "question": q, "answerable": False, "style": style,
                 "gold_sections": [], "reference_answer": "Tidak ditemukan di pedoman.", "note": why})

with open("golden_set.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"{len(rows)} rows: {len(A)} answerable, {len(U)} unanswerable")
