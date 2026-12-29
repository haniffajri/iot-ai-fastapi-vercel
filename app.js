const SUPABASE_URL = "https://PROJECT_REF.supabase.co";
const SUPABASE_ANON_KEY = "ANON_KEY_KAMU";
const sbHeaders = { apikey: SUPABASE_ANON_KEY, Authorization: `Bearer ${SUPABASE_ANON_KEY}` };

async function refresh() {
  const logs = await (await fetch(
    `${SUPABASE_URL}/rest/v1/soil_ph_logs?select=created_at,device_id,ph,moisture,uv,pump_on,uv_on&order=created_at.desc&limit=20`,
    { headers: sbHeaders }
  )).json();

  document.getElementById("rows").innerHTML = logs.map(r => `
    <tr>
      <td>${new Date(r.created_at).toLocaleString("id-ID")}</td>
      <td>${r.device_id}</td><td>${r.ph}</td><td>${r.moisture}%</td><td>${r.uv}</td>
      <td>${r.pump_on ? "ON" : "OFF"}</td><td>${r.uv_on ? "ON" : "OFF"}</td>
    </tr>`).join("");

  const ai = await (await fetch(
    `${SUPABASE_URL}/rest/v1/ai_insights?select=summary,anomaly_flag&order=created_at.desc&limit=1`,
    { headers: sbHeaders }
  )).json();

  const card = document.getElementById("aiCard");
  document.getElementById("aiBox").textContent = ai[0]?.summary || "Belum ada ringkasan.";
  card.classList.toggle("alert", Boolean(ai[0]?.anomaly_flag));
}

document.getElementById("btnAi").addEventListener("click", async () => {
  document.getElementById("aiBox").textContent = "Memproses...";
  await fetch("/api/analyze-ai", { method: "POST" });
  await refresh();
});

refresh();
setInterval(refresh, 15000);
