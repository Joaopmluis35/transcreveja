export default {
  async scheduled() {
    const inicio = Date.now();
    const res = await fetch("https://api.ouviescrevi.pt/api/status", {
      headers: { "User-Agent": "ouviescrevi-manter-acordada" },
      signal: AbortSignal.timeout(120_000), // acordar pode levar mais de 1 min
    });
    console.log(`${res.status} em ${Date.now() - inicio} ms`);
    // Lançar erro faz a visita aparecer como falhada no painel da Cloudflare.
    if (!res.ok) throw new Error(`API respondeu ${res.status}`);
  },
};
