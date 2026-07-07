# Imobiliár[IA]

Demo de imobiliária fictícia (Itajaí-SC) com **busca por linguagem natural — texto ou áudio**.
O cliente descreve o imóvel como falaria com um corretor; a IA transcreve, interpreta e
retorna os imóveis compatíveis do portfólio (Balneário Camboriú, Itapema, Porto Belo,
Bombinhas e Itajaí).

Criado por **Lucas Charão — IAXLAB** como demonstração de IA aplicada ao mercado imobiliário.

## Arquitetura

```
web/   → site estático (Vercel) — barra de busca única com texto + áudio (MediaRecorder)
api/   → FastAPI (VPS iaxlab, https://imob-api.iaxlab.top)
         POST /search: áudio → Groq Whisper (transcrição PT-BR)
                       texto → Claude Haiku (extração de filtros estruturados)
                       → matching + ranking local sobre properties.json (22 imóveis mock)
```

- Fotos dos imóveis: geradas por IA (mock).
- Fallback sem LLM: extração de filtros por palavras-chave (o site nunca fica mudo).

## Rodar local

```bash
# API
cd api && pip install -r requirements.txt
GROQ_API_KEY=... ANTHROPIC_API_KEY=... uvicorn main:app --port 8010

# Web
cd web && python3 -m http.server 3000
# abrir http://localhost:3000 (o front aponta pra localhost:8010 automaticamente)
```

## Deploy

- **API (VPS):** `scp` do diretório pra `/root/imobiliar-ia` → `docker compose up -d --build`.
  Roteamento via Traefik file provider (`/etc/easypanel/traefik/config/imob-api.yaml`).
- **Web (Vercel):** deploy estático do diretório `web/`.
