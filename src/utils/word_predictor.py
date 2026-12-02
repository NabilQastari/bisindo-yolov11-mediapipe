"""
word_predictor.py: Lightweight Indonesian Word Prediction & Autocomplete for BISINDO.

Suggests top matching Indonesian words as the user spells letters live,
allowing 1-pose confirmation via the ENTER hand gesture.
"""

from typing import List


# Common daily Indonesian words & academic/conversation vocabulary (uppercase)
INDONESIAN_LEXICON: List[str] = [
    # Sapaan & dasar
    "HALO", "HAI", "SELAMAT", "PAGI", "SIANG", "SORE", "MALAM", "APA", "KABAR",
    "BAIK", "TERIMA", "KASIH", "MAAF", "PERMISI", "TOLONG", "SILAKAN", "SAMPAI", "JUMPA",
    "YA", "TIDAK", "BUKAN", "BELUM", "SUDAH", "BISA", "BOLEH", "MAU", "INGIN", "AKAN",
    # Kata ganti & orang
    "SAYA", "AKU", "KAMU", "ANDA", "KITA", "KAMI", "MEREKA", "DIA", "BELIAU",
    "NAMA", "SIAPA", "ORANG", "TEMAN", "SAHABAT", "KELUARGA", "IBU", "AYAH", "BAPAK",
    "KAKAK", "ADIK", "ANAK", "DOSEN", "MAHASISWA", "GURU", "DOKTER",
    # Tanya & hubung
    "DIMANA", "KEMANA", "DARI", "KAPAN", "KENAPA", "MENGAPA", "BAGAIMANA", "BERAPA",
    "YANG", "DAN", "ATAU", "TAPI", "KARENA", "UNTUK", "DENGAN", "PADA", "SINI", "SANA",
    # Aktivitas & perasaan
    "MAKAN", "MINUM", "TIDUR", "BANGUN", "JALAN", "PULANG", "PERGI", "DATANG", "MASUK",
    "KELUAR", "DUDUK", "BERDIRI", "LIHAT", "DENGAR", "BICARA", "BACA", "TULIS",
    "BELAJAR", "KULIAH", "KERJA", "ISTIRAHAT", "TUNGGU", "MULAI", "SELESAI", "LANJUT",
    "COBA", "BANTU", "TANYA", "JAWAB", "PAHAM", "MENGERTI", "TAHU", "LUPA", "INGAT",
    "SENANG", "BAHAGIA", "SEDIH", "MARAH", "TAKUT", "CAPEK", "LELAH", "LAPAR", "HAUS",
    "SAKIT", "SEHAT", "SUKA", "CINTA", "SAYANG", "RINDU", "BAGUS", "HEBAT", "BENAR", "SALAH",
    # Tempat, benda, kuliah
    "RUMAH", "KAMPUS", "KELAS", "KANTOR", "SEKOLAH", "RUANGAN", "KAMAR", "PASAR", "TOKO",
    "BISINDO", "ISYARAT", "BAHASA", "TANGAN", "HURUF", "KATA", "KALIMAT", "SUARA",
    "BUKU", "PENA", "KERTAS", "LAPTOP", "KOMPUTER", "KAMERA", "WEBCAM", "LAYAR",
    "TUGAS", "UJIAN", "KUIS", "NILAI", "PRESENTASI", "PROYEK", "LAPORAN", "CITRA",
    "AIR", "NASI", "ROTI", "KOPI", "TEH", "SUSU", "MAKANAN", "MINUMAN",
    # Waktu & angka
    "HARI", "INI", "ITU", "BESOK", "KEMARIN", "SEKARANG", "NANTI", "TADI", "LALU",
    "SATU", "DUA", "TIGA", "EMPAT", "LIMA", "ENAM", "TUJUH", "DELAPAN", "SEMBILAN", "SEPULUH",
    "CEPAT", "LAMBAT", "BESAR", "KECIL", "BANYAK", "SEDIKIT", "BARU", "LAMA",
    # Tambahan percakapan sehari-hari & kampus
    "ALAMAT", "AMBIL", "ANTAR", "ATAS", "BAWA", "BAWAH", "BELI", "BERI", "BERITA",
    "BUKA", "TUTUP", "CARI", "CERITA", "CUKUP", "DALAM", "DAPAT", "DEKAT", "JAUH",
    "DEPAN", "BELAKANG", "DULU", "FOTO", "GAMBAR", "GANTI", "GUNAKAN", "HAPUS",
    "HARAP", "HARUS", "HIDUP", "IKUT", "INDAH", "INFORMASI", "IZIN", "JADI",
    "JAGA", "JANJI", "JAWABAN", "JELAS", "JUAL", "KATAKAN", "KEADAAN", "KEGIATAN",
    "KELUAR", "KENAL", "KESEHATAN", "KIRIM", "KOTA", "KURANG", "LAIN", "LANGSUNG",
    "LEBIH", "LEWAT", "LUAR", "MAIN", "MASALAH", "MASIH", "MEMANG", "MEMBANTU",
    "MENCARI", "MENDAPAT", "MENGIKUTI", "MENJADI", "MENULIS", "MENUNGGU", "MERASA",
    "MINTA", "MOBIL", "MOTOR", "MUDAH", "SULIT", "MUNGKIN", "NAIK", "TURUN",
    "OLAHRAGA", "PAKAI", "PANAS", "DINGIN", "PANDAI", "PANGGIL", "PANJANG", "PENDEK",
    "PENTING", "PERCAYA", "PERLU", "PERTAMA", "PESAN", "PILIH", "PINTAR", "PIKIR",
    "PROGRAM", "RAMAI", "SEPI", "RASA", "RENCANA", "SALAM", "SAMA", "SAMPAI",
    "SARAN", "SEBENTAR", "SEBELUM", "SESUDAH", "SELALU", "SEMUA", "SENDIRI",
    "SERING", "SIAP", "SIBUK", "SOAL", "SUASANA", "SUNGGUH", "SURAT", "TANGGAL",
    "TEMPAT", "TENANG", "TENTU", "TERJADI", "TERUS", "TETAP", "TIBA", "TINGGAL",
    "TUJUAN", "TULISAN", "ULANG", "UMUM", "UTAMA", "WAKTU", "WARNA", "WAJAH",
]


class WordPredictor:
    def __init__(self, extra_words: List[str] = None):
        seen = set()
        self.lexicon: List[str] = []
        for w in INDONESIAN_LEXICON + (extra_words or []):
            wu = w.strip().upper()
            if wu and wu not in seen:
                seen.add(wu)
                self.lexicon.append(wu)

    def learn_word(self, word: str):
        """Promotes a confirmed word to the front of the lexicon for faster future suggestions."""
        w = word.strip().upper()
        if len(w) >= 2 and w.isalpha():
            if w in self.lexicon:
                self.lexicon.remove(w)
            self.lexicon.insert(0, w)

    def suggest(self, prefix: str, top_k: int = 3) -> List[str]:
        """
        Returns up to top_k Indonesian words starting with `prefix`.
        Exact prefix matches rank first, then shorter common words.
        """
        p = prefix.strip().upper()
        if not p:
            return []

        exact = [w for w in self.lexicon if w == p]
        starts = [w for w in self.lexicon if w.startswith(p) and w != p]
        # Prefer shorter natural completions among starts
        starts.sort(key=lambda w: (len(w), w))
        return (exact + starts)[:top_k]
