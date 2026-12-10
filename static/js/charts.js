document.addEventListener("DOMContentLoaded", function () {
  const rawData = document.getElementById("chart-data");
  if (!rawData) return;
  const chartData = JSON.parse(rawData.textContent);

  const rupiah = (n) => "Rp " + Number(n).toLocaleString("id-ID", { maximumFractionDigits: 0 });

  /* ===== Grafik garis: proyeksi sisa hutang ===== */
  new Chart(document.getElementById("debtChart"), {
    type: "line",
    data: {
      labels: chartData.labels,
      datasets: [
        {
          label: "Sisa Hutang (Cicilan Standar)",
          data: chartData.saldo_standar,
          borderColor: "#7a1428",
          backgroundColor: "rgba(122, 20, 40, 0.10)",
          fill: true,
          tension: 0.3,
        },
        {
          label: "Sisa Hutang (Saran Akselerasi ML)",
          data: chartData.saldo_akselerasi,
          borderColor: "#c9a227",
          borderWidth: 3,
          borderDash: [6, 5],
          fill: false,
          tension: 0.3,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        tooltip: {
          callbacks: {
            label: (ctx) => ctx.dataset.label + ": " + rupiah(ctx.parsed.y),
          },
        },
      },
      scales: {
        y: { ticks: { callback: (v) => rupiah(v) } },
      },
    },
  });

  /* ===== Grafik donat: alokasi pemasukan + persentase ===== */
  const alokasi = chartData.alokasi.map(Number);
  const total = alokasi.reduce((a, b) => a + b, 0);
  const persen = (v) => (total ? (v / total) * 100 : 0);
  const fmtPersen = (v) => persen(v).toFixed(1).replace(".", ",") + "%";

  const namaPos = ["Cicilan Hutang", "Kebutuhan Pokok", "Tabungan & Sisa Kas"];
  const warnaPos = ["#7a1428", "#c9a227", "#198754"];
  const warnaTeks = ["#ffffff", "#3b0a14", "#ffffff"]; // supaya terbaca di tiap warna

  // Plugin: tulis persentase langsung di atas potongan donat
  const persenDiGrafik = {
    id: "persenDiGrafik",
    afterDatasetsDraw(chart) {
      const { ctx } = chart;
      chart.getDatasetMeta(0).data.forEach((arc, i) => {
        if (persen(alokasi[i]) < 4) return; // potongan terlalu kecil, lewati
        const pos = arc.tooltipPosition();
        ctx.save();
        ctx.fillStyle = warnaTeks[i];
        ctx.font = "bold 14px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(fmtPersen(alokasi[i]), pos.x, pos.y);
        ctx.restore();
      });
    },
  };

  new Chart(document.getElementById("budgetChart"), {
    type: "doughnut",
    data: {
      // persentase juga muncul di legenda
      labels: namaPos.map((n, i) => `${n} (${fmtPersen(alokasi[i])})`),
      datasets: [
        {
          data: alokasi,
          backgroundColor: warnaPos,
          borderColor: "#ffffff",
          borderWidth: 2,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { position: "bottom" },
        tooltip: {
          callbacks: {
            label: (ctx) => ` ${rupiah(ctx.parsed)} (${fmtPersen(ctx.parsed)})`,
          },
        },
      },
    },
    plugins: [persenDiGrafik],
  });
});