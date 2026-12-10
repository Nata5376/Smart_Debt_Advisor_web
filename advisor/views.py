from datetime import date
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth import login
from django.contrib.auth.forms import UserCreationForm
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from .models import DebtSimulation
from .utils.predictor import run_prediction
from .utils import exporters


def register_view(request):
    if request.user.is_authenticated:
        return redirect('index')
    if request.method == 'POST':
        form = UserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            messages.success(request, "Registrasi berhasil! Selamat datang di SmartDebt ML.")
            return redirect('index')
    else:
        form = UserCreationForm()
    return render(request, 'registration/register.html', {'form': form})


@login_required
def index(request):
    if request.method == 'POST':
        nama_hutang = request.POST.get('nama_hutang', 'Pinjaman Utama')
        pemasukan = float(request.POST.get('pemasukan', 3000000))
        total_hutang = float(request.POST.get('total_hutang', 10000000))
        tenor_bulan = int(request.POST.get('tenor_bulan', 12))
        pengeluaran_pokok = float(request.POST.get('pengeluaran_pokok', 1500000))
        jatuh_tempo = int(request.POST.get('tanggal_jatuh_tempo', 25))

        hasil = run_prediction(pemasukan, total_hutang, tenor_bulan, pengeluaran_pokok)

        sim = DebtSimulation.objects.create(
            user=request.user,
            nama_hutang=nama_hutang,
            pemasukan=pemasukan,
            total_hutang=total_hutang,
            tenor_bulan=tenor_bulan,
            pengeluaran_pokok=pengeluaran_pokok,
            tanggal_jatuh_tempo=jatuh_tempo,
            dti_ratio=hasil.get('dti_ratio', 0),
            eir_ratio=hasil.get('eir_ratio', 0),
            disposable_income=hasil.get('disposable_income', 0),
            risiko_rf=hasil.get('risiko_rf', 'Medium Risk'),
            prob_rf=hasil.get('prob_rf', 0),
            risiko_xgb=hasil.get('risiko_xgb', 'Medium Risk'),
            prob_xgb=hasil.get('prob_xgb', 0),
            rekomendasi_cicilan=hasil.get('rekomendasi_cicilan', 0),
            rekomendasi_tabungan=hasil.get('rekomendasi_tabungan', 0),
            saran_teks=hasil.get('saran_teks', ''),
        )

        hasil['input'] = {
            'nama_hutang': nama_hutang,
            'pemasukan': pemasukan,
            'total_hutang': total_hutang,
            'tenor_bulan': tenor_bulan,
            'pengeluaran_pokok': pengeluaran_pokok,
            'tanggal_jatuh_tempo': jatuh_tempo,
        }
        request.session['last_simulation'] = hasil
        return redirect('dashboard_detail', sim_id=sim.id)

    return render(request, 'index.html')


@login_required
def dashboard(request, sim_id=None):
    if sim_id:
        sim = get_object_or_404(DebtSimulation, id=sim_id, user=request.user)
    else:
        sim = DebtSimulation.objects.filter(user=request.user).order_by('-created_at').first()
        if not sim:
            return redirect('index')

    hasil = run_prediction(sim.pemasukan, sim.total_hutang, sim.tenor_bulan, sim.pengeluaran_pokok)
    hasil['input'] = {
        'nama_hutang': sim.nama_hutang,
        'pemasukan': sim.pemasukan,
        'total_hutang': sim.total_hutang,
        'tenor_bulan': sim.tenor_bulan,
        'pengeluaran_pokok': sim.pengeluaran_pokok,
        'tanggal_jatuh_tempo': sim.tanggal_jatuh_tempo,
    }
    request.session['last_simulation'] = hasil
    return render(request, 'dashboard.html', {'hasil': hasil, 'sim': sim})


@login_required
def history(request):
    simulations = DebtSimulation.objects.filter(user=request.user).order_by('-created_at')
    hari_ini = date.today().day

    reminders = []
    for sim in simulations:
        if not sim.status_lunas:
            selisih = sim.tanggal_jatuh_tempo - hari_ini
            if -2 <= selisih <= 3:
                status_label = (
                    'Hari Ini!'
                    if selisih == 0
                    else (f'{selisih} hari lagi' if selisih > 0 else f'Terlewat {abs(selisih)} hari')
                )
                reminders.append({'sim': sim, 'status': status_label})

    return render(request, 'history.html', {
        'simulations': simulations,
        'reminders': reminders,
        'hari_ini': hari_ini,
    })


@login_required
def mark_paid(request, sim_id):
    if request.method == 'POST':
        sim = get_object_or_404(DebtSimulation, id=sim_id, user=request.user)
        if sim.bulan_terbayar < sim.tenor_bulan:
            sim.bulan_terbayar += 1
            sim.save()
            messages.success(
                request,
                f"Pembayaran bulan ke-{sim.bulan_terbayar} untuk '{sim.nama_hutang}' berhasil dicatat!"
            )
    return redirect('history')

@login_required
def delete_simulation(request, sim_id):
    if request.method == 'POST':
        sim = get_object_or_404(DebtSimulation, id=sim_id, user=request.user)
        nama = sim.nama_hutang
        sim.delete()
        messages.success(request, f"Riwayat '{nama}' berhasil dihapus.")
    return redirect('history')

@login_required
def export_excel(request):
    hasil = request.session.get('last_simulation') or run_prediction(3000000, 10000000, 12, 1500000)
    return exporters.export_excel_response(hasil)


@login_required
def export_pdf(request):
    hasil = request.session.get('last_simulation') or run_prediction(3000000, 10000000, 12, 1500000)
    if hasattr(exporters, 'export_pdf_response'):
        return exporters.export_pdf_response(hasil)
    return redirect('dashboard')