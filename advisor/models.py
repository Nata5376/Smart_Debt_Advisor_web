from django.db import models
from django.contrib.auth.models import User


class DebtSimulation(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='simulations')
    nama_hutang = models.CharField(max_length=100, default='Pinjaman Utama')
    pemasukan = models.FloatField()
    total_hutang = models.FloatField()
    tenor_bulan = models.IntegerField()
    pengeluaran_pokok = models.FloatField()
    tanggal_jatuh_tempo = models.IntegerField(default=25)

    # Hasil Feature Engineering & Prediksi ML
    dti_ratio = models.FloatField(default=0)
    eir_ratio = models.FloatField(default=0)
    disposable_income = models.FloatField(default=0)
    risiko_rf = models.CharField(max_length=50, default='Medium Risk')
    prob_rf = models.FloatField(default=0)
    risiko_xgb = models.CharField(max_length=50, default='Medium Risk')
    prob_xgb = models.FloatField(default=0)
    rekomendasi_cicilan = models.FloatField(default=0)
    rekomendasi_tabungan = models.FloatField(default=0)
    saran_teks = models.TextField(blank=True)

    # Tracking Progres Pelunasan & Reminder
    bulan_terbayar = models.IntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    @property
    def cicilan_per_bulan(self):
        return round(self.total_hutang / max(self.tenor_bulan, 1))

    @property
    def sisa_hutang_sekarang(self):
        terbayar = self.cicilan_per_bulan * self.bulan_terbayar
        return max(0, round(self.total_hutang - terbayar))

    @property
    def persentase_lunas(self):
        if self.tenor_bulan <= 0:
            return 100
        return min(100, round((self.bulan_terbayar / self.tenor_bulan) * 100))

    @property
    def status_lunas(self):
        return self.bulan_terbayar >= self.tenor_bulan

    def __str__(self):
        return f"{self.user.username} - {self.nama_hutang} (Rp {self.total_hutang:,.0f})"